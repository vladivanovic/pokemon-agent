#!/usr/bin/env python3
"""play_full_game.py - the whole game, one process, from power-on.

    python3 play_full_game.py --rom /path/to/pokered.gbc
    python3 play_full_game.py --rom ... --web 8000        # + live viewer
    python3 play_full_game.py --out run --resume          # continue a run
    python3 play_full_game.py --list-phases               # the phase table

This is a thin orchestration layer over run_real.py: every phase calls
the SAME ported leg functions that produced the completed save line
(docs/supervisor-training.md sections 1-28, chain head
probe167/post-league.state). The runner adds what the probes did by
hand: sequencing, a save-state checkpoint after every phase
(run/checkpoints/NN-phase.state), a progress log (run/progress.log)
with RAM-verified evidence per phase, and bounded retries - a failed
phase is retried from its start checkpoint at most --max-retries
times, then the runner STOPS and reports. It never skips a phase and
never thrashes forever.

Decision branches are the completed save line's, because the ported
functions encode them: Squirtle starter, Fire Stone -> Arcanine,
Hitmonlee at the Dojo, Surf + Strength on Lapras, the Route 16
Snorlax CAUGHT (Master Ball never thrown), the Mansion grinds, and
the League team (Blastoise / Lapras / Snorlax / Arcanine + bench).

Honesty: each phase is individually proven and most segments were
cold-replayed from checkpoints during the storyline build, but no
single-process power-on-to-credits soak has been run yet - that is
the remaining hardening step, and exactly what this runner is for.
The two hand-written journey glues (fly-journey, snorlax-journey)
are the least-replayed segments; both are bounded and fail loudly.

The optional web viewer (web_viewer.py, stdlib only) serves the live
frame + state JSON on localhost; --host 0.0.0.0 opts into LAN access
(e.g. watching an Orin run from another machine on your network).

--directives FILE turns on the live redirect channel (directives.py):
external processes append JSON Lines - validated goals that pre-empt
the storyline, pause/resume/stop - and the runner services them at
phase boundaries and between executor rounds. With --web, the
channel defaults to run/directives.jsonl and the viewer page gets a
redirect form (POST /directive is the same channel's second door).

Diversion durability (docs S47): a goal/quest diversion that
COMPLETES at a phase boundary re-bases that phase's retry
checkpoint onto the post-diversion state (run/checkpoints/
NN-phase-diverted.state, logged and audited), so a failed first
attempt can no longer rewind the diversion by restoring the
pre-diversion checkpoint (probe185's rewind, docs S46.4).

--record DIR captures the run to video in-process (docs S49):
the emulator frame hook keeps 1-in-N frames (default N=64) of
each phase ATTEMPT, piped to ffmpeg as that attempt's segment;
only the winning attempt's segment survives, so the assembled
video is the winning segment of every phase in storyline order
(failed attempts are logged in DIR/frames.jsonl, never filmed
into the final cut). assemble_recording.py concatenates the
winning segments into one MP4 plus a chapters file.
"""

from __future__ import annotations

import os

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import argparse
import io
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

# Importing run_real first: it sets the same SDL dummy drivers and
# carries every ported phase function this runner sequences.
import run_real as rr
from agent.executor import Executor, SmartFightPolicy
from agent.goals import validate_goal
from agent.memory import EpisodicMemory
from agent.planner import ChecklistPlanner, LLMPlanner
from agent.pyboy_emu import PyBoyEmulator
from agent.supervisor_log import SupervisorLog
from agent.world import default_world

SPECIES_SQUIRTLE = 0xB1   # pokered pokemon_constants.asm


class DirectiveStop(Exception):
    """A stop directive landed mid-phase: unwind to the runner,
    which checkpoints run/stopped.state and halts cleanly."""


class _OneShotPlanner:
    """Returns one fixed goal, then None. Lets an external goal ride
    the executor's own loop - battle/dialog handling, validation,
    outcome recording - instead of a parallel execution path."""

    def __init__(self, goal):
        self._goal = goal

    def propose(self, state, world, memory):
        goal, self._goal = self._goal, None
        return goal


# Bounds for re-proposing ONE external goal inside Ctx.execute_goal
# (docs S45). Sized from probe183's attrition data, not guessed: a
# journey advances one battle/dialog interruption per executor run,
# and the longest single-goal journeys a directive can plausibly
# ask for - a full Mt. Moon crossing, ~300 steps at cave encounter
# rates - burn roughly 15-25 runs, so 30 leaves headroom without
# pretending to be infinite. The no-progress bound is the real
# brake: 3 consecutive attempts ending on the exact tile they
# started on means the situation is not changing, and no cap size
# fixes that.
GOAL_MAX_ATTEMPTS = 30
GOAL_NO_PROGRESS_LIMIT = 3


# ---------------------------------------------------------------- ctx

class Ctx:
    """Everything a phase needs: emulator, executor, logging, states."""

    def __init__(self, rom: str, out_dir, supervisor: str = "off",
                 player: str = "VLAD", rival: str = "GARY"):
        self.rom = rom
        self.out_dir = Path(out_dir)
        self.supervisor = supervisor
        self.player = player
        self.rival = rival
        self.world = default_world()
        self.emu: Optional[PyBoyEmulator] = None
        self.ex: Optional[Executor] = None
        self.memory: Optional[EpisodicMemory] = None
        self.recent: list[str] = []
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.out_dir / "progress.log"
        # Completed diversions serviced through the channel, in
        # service order: {"kind": "goal"|"quest", "summary": ...,
        # "detail": ...}. execute_goal records on success,
        # execute_quest on "executed" - refusals and failures
        # never land here. The Runner diffs this list around each
        # boundary service and re-bases the phase's retry
        # checkpoint when it grew (docs S47).
        self.diversions: list[dict] = []
        # Phase video recorder (--record, docs S49); None until
        # main wires one in. The frame hook feeds it.
        self.recorder = None
        # Live redirect channel (directives.py); None until enabled.
        self.channel = None
        self.directives_path: Optional[Path] = None
        self.audit_path: Optional[Path] = None
        # Wall time of the frame hook's last channel peek.
        self._hook_last = 0.0

    # -- lifecycle ---------------------------------------------------
    def _build_executor(self) -> None:
        # Mirrors run_real.main()'s construction exactly.
        if self.supervisor == "adapter":
            planner = LLMPlanner(
                endpoint="inline", model="inline:adapter",
                adapter=str(Path(__file__).parent / "training_output"
                            / "qwen_supervisor_v2" / "final"),
                base_model="/home/vlad/models/Qwen3.5-4B")
        elif self.supervisor == "stock":
            planner = LLMPlanner(
                endpoint="inline", model="inline:stock", adapter=None,
                base_model="/home/vlad/models/Qwen3.5-4B")
        else:
            planner = ChecklistPlanner()
        self.memory = EpisodicMemory()
        self.ex = Executor(self.emu, self.world, planner, self.memory,
                           battle_policy=SmartFightPolicy())
        if self.emu is not None:
            self.emu.frame_hook = self._frame_hook

    def _frame_hook(self) -> None:
        """The emulator's frame hook (every 16 frames): directive
        stop/pause enforcement first (it may raise DirectiveStop),
        then the phase recorder's capture, when one is wired in."""
        self._directive_frame_hook()
        rec = self.recorder
        if rec is not None:
            rec.capture(self)

    def boot_fresh(self) -> None:
        self.emu = PyBoyEmulator(self.rom)
        self._build_executor()

    def reboot(self) -> None:
        """Fresh power-on (phase-0 retries have no checkpoint)."""
        self.boot_fresh()

    def load_state(self, path) -> None:
        if self.emu is None:
            self.emu = PyBoyEmulator(self.rom)
            self._build_executor()
        self.emu.load_state(str(path))
        self.emu.tick(30)

    def save_state(self, path) -> None:
        self.emu.save_state(str(path))

    # -- reads / logging ----------------------------------------------
    def state(self):
        return self.emu.read_state()

    def note(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.recent.append(line)
        self.recent = self.recent[-40:]
        with open(self.progress_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # -- live redirect channel (directives.py host interface) ---------
    def read_state(self):
        return self.state()

    @staticmethod
    def _goal_satisfied(goal, state) -> bool:
        """RAM truth: is the player standing where this goto goal
        points? Map-level goals are satisfied by being on the map;
        xy goals need the exact tile."""
        if state.map_id != goal.target_map:
            return False
        if goal.target_xy is None:
            return True
        return (state.x, state.y) == tuple(goal.target_xy)

    def _append_audit(self, record) -> None:
        """Append one JSON record to the directives audit.
        No-op until the channel is enabled (audit_path set by
        enable_directives)."""
        if self.audit_path is None:
            return
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def _audit_attempt(self, goal, attempt, result, detail) -> None:
        """One line per execute_goal attempt in the directives
        audit, next to the channel's own per-directive record: a
        diverted goal's retry history stays exactly-once and
        inspectable (docs S45). No-op until the channel is enabled
        (audit_path set by enable_directives)."""
        self._append_audit({
            "kind": "directive-attempt",
            "t": time.time(),
            "ts": datetime.now(timezone.utc).isoformat(),
            "source": "external",
            "goal": goal.key(),
            "target_map_name": self.world.map_name(goal.target_map),
            "attempt": attempt,
            "result": result,
            "detail": detail,
        })

    def _record_diversion(self, kind, summary, detail) -> None:
        """A diversion COMPLETED through the channel (a goal
        executed, a quest executed). The Runner watches this
        list around boundary services: growth means the live
        state is now a post-diversion timeline that a phase
        retry must resume from, not rewind (docs S47).
        Refusals and failures never reach this method - their
        partial state is not a sanctioned timeline."""
        self.diversions.append({"kind": kind, "summary": summary,
                                "detail": detail})

    def audit_diversion_rebase(self, phase, checkpoint, superseded,
                               diversions, adopted, reason="") -> None:
        """The audit half of the Runner's diversion re-base
        (docs S47): one record per boundary at which a
        completed diversion met the retry base - adopted or
        refused (insane state, failed save), with the cause."""
        self._append_audit({
            "kind": "diversion-rebase",
            "t": time.time(),
            "ts": datetime.now(timezone.utc).isoformat(),
            "source": "runner",
            "phase": phase,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "superseded": str(superseded) if superseded else None,
            "diversions": diversions,
            "adopted": adopted,
            "detail": reason,
        })

    def execute_goal(self, goal, max_attempts=None,
                     no_progress_limit=None):
        """Host endpoint for {"goal": ...} directives: run one
        validated goal via _execute_goal's bounded re-proposal
        loop, and record the completion as a diversion so the
        Runner can re-base the phase retry checkpoint on the
        post-diversion state (docs S47)."""
        success, detail = self._execute_goal(goal, max_attempts,
                                             no_progress_limit)
        if success:
            self._record_diversion("goal", goal.key(), detail)
        return success, detail

    def _execute_goal(self, goal, max_attempts=None,
                      no_progress_limit=None):
        """Run ONE already-validated external goal to completion,
        re-proposing it the way the storyline loop does (docs S45).

        A single Executor.run(max_goals=1) treats the first battle
        or dialog that interrupts the journey walk as terminal
        "stuck" - probe183's diversions died 0/4 on exactly that,
        while the storyline survives the identical behaviour by
        re-proposing every round (the opening loop settles, forgives
        the goal and goes again; positions advance between rounds).
        This loop mirrors that discipline for one external goal,
        bounded two ways: at most `max_attempts` executor runs, and
        at most `no_progress_limit` consecutive attempts that end
        on the exact tile they started on. Before every attempt the
        goal is re-validated against live RAM: a goal that has
        become satisfied returns success without an executor run,
        and a goal the validator now refuses stops the loop with
        that verdict - attempts are never forced past the gate.
        "blocked" outcomes (a validator refusal inside the
        executor, or its event/macro verdict) are terminal, not
        retried. A blackout is an ordinary state change: the retry
        re-validates from the heal point and walks again, exactly
        as a storyline round would. A stop directive that lands
        mid-diversion aborts the loop between attempts, so the
        channel's service() can halt the run at once. Every attempt
        is noted and written to the directives audit (kind
        "directive-attempt"). Returns (success, detail).
        (The DirectiveChannel host protocol - directives.py.)"""
        if max_attempts is None:
            max_attempts = GOAL_MAX_ATTEMPTS
        if no_progress_limit is None:
            no_progress_limit = GOAL_NO_PROGRESS_LIMIT
        ex = self.ex
        goal_name = self.world.map_name(goal.target_map)
        state = self.state()
        if self._goal_satisfied(goal, state):
            detail = (f"executor: goal already satisfied at "
                      f"{goal_name} ({state.x},{state.y}) - "
                      "no executor run needed")
            self.note(f"DIRECTIVE {goal.key()}: {detail}")
            self._audit_attempt(goal, 0, "satisfied", detail)
            return True, detail
        streak = 0
        attempt = 0
        while True:
            attempt += 1
            verdict = validate_goal(goal, self.state(), self.world,
                                    self.memory)
            if not verdict.ok:
                why = "; ".join(verdict.problems)
                detail = (f"validator refused before attempt "
                          f"{attempt}: {why}")
                self.note(f"DIRECTIVE {goal.key()} attempt "
                          f"{attempt}: REFUSED - {why}")
                self._audit_attempt(goal, attempt, "refused", detail)
                return False, detail
            start = self.state()
            start_fp = (start.map_id, start.x, start.y)
            old = ex.planner
            ex.planner = _OneShotPlanner(goal)
            try:
                result = ex.run(max_goals=1)
            finally:
                ex.planner = old
            entry = result.log[-1] if result.log else {}
            if result.goals_done >= 1:
                st = self.state()
                detail = (f"executor: complete after {attempt} "
                          f"attempt(s); at "
                          f"{self.world.map_name(st.map_id)} "
                          f"({st.x},{st.y})")
                self.note(f"DIRECTIVE {goal.key()} attempt "
                          f"{attempt}: complete")
                self._audit_attempt(goal, attempt, "complete", detail)
                return True, detail
            detail0 = entry.get("error") or "; ".join(
                entry.get("problems", [])) or result.status
            base = f"executor: {result.status}: {detail0}"
            self._audit_attempt(goal, attempt, result.status, base)
            if result.status == "blocked":
                # Terminal: a validator refusal inside the executor
                # or its event/macro verdict. Satisfaction first -
                # for a travel goal, standing on the target map IS
                # the arrival the executor calls an event.
                st = self.state()
                if self._goal_satisfied(goal, st):
                    detail = (f"executor: arrived at {goal_name} "
                              f"({st.x},{st.y}) after {attempt} "
                              f"attempt(s) (executor verdict: "
                              f"{detail0})")
                    self.note(f"DIRECTIVE {goal.key()} attempt "
                              f"{attempt}: satisfied")
                    return True, detail
                self.note(f"DIRECTIVE {goal.key()} attempt "
                          f"{attempt}: blocked (terminal)")
                return False, base
            if result.status not in ("stuck", "step_limit"):
                self.note(f"DIRECTIVE {goal.key()} attempt "
                          f"{attempt}: {result.status} (not "
                          "retryable; not guessing)")
                return False, base
            # Stuck-class failure: settle the way the storyline
            # loop does, then judge progress before re-proposing.
            self.emu.wait_free()
            st = self.state()
            if self._goal_satisfied(goal, st):
                detail = (f"executor: arrived at {goal_name} "
                          f"({st.x},{st.y}) after {attempt} "
                          "attempt(s)")
                self.note(f"DIRECTIVE {goal.key()} attempt "
                          f"{attempt}: satisfied")
                return True, detail
            end_fp = (st.map_id, st.x, st.y)
            streak = streak + 1 if end_fp == start_fp else 0
            here = (f"{self.world.map_name(st.map_id)} "
                    f"({st.x},{st.y})")
            self.note(f"DIRECTIVE {goal.key()} attempt "
                      f"{attempt}/{max_attempts}: {base} - at "
                      f"{here}, no-progress streak {streak}")
            if streak >= no_progress_limit:
                return False, (
                    f"{base} - no progress in {streak} consecutive "
                    f"attempts (still at {here}); giving up after "
                    f"{attempt} attempt(s)")
            if attempt >= max_attempts:
                return False, (
                    f"{base} - attempt budget exhausted "
                    f"({max_attempts}); still at {here}")
            if self.channel is not None:
                stop_pending, _paused = \
                    self.channel.pending_controls()
                if stop_pending:
                    return False, (
                        f"{base} - aborted before attempt "
                        f"{attempt + 1}: a stop directive is "
                        "pending; service() will halt the run")
            # The storyline's own move (opening loop): the round
            # changed the situation - a battle was fought, a dialog
            # cleared, the position attrited - so the validator's
            # failure budget for this goal starts fresh.
            if self.memory is not None:
                self.memory.forgive(goal.key())

    def execute_quest(self, name, args):
        """Run ONE named side quest (quests.py) against the
        live game - the DirectiveChannel host endpoint for
        {"quest": ...} directives. quests.run_quest validates
        args and preconditions itself and returns outcomes as
        results, so this maps them onto the channel's audit
        vocabulary: ok -> executed, refused -> rejected (the
        reason is the detail), failed -> failed. Returns
        (outcome, detail)."""
        import quests as quest_lib
        result = quest_lib.run_quest(
            self.emu, self.ex, name, args,
            log=lambda m: self.note(m),
            checkpoint_dir=self.out_dir / "quest-checkpoints")
        outcome = {"ok": "executed", "refused": "rejected",
                   "failed": "failed"}[result.outcome]
        if outcome == "executed":
            # A completed quest is a diversion: the Runner
            # re-bases the phase retry checkpoint on the state
            # it leaves behind (docs S47).
            self._record_diversion("quest", name, result.detail)
        return outcome, result.detail

    def enable_directives(self, path) -> None:
        from directives import DirectiveChannel
        self.directives_path = Path(path)
        self.audit_path = self.out_dir / "directives-audit.jsonl"
        self.channel = DirectiveChannel(
            self.directives_path,
            self.out_dir / "directives.offset",
            host=self,
            slog=SupervisorLog(self.out_dir / "supervisor_log.jsonl"),
            audit_path=self.audit_path)
        self.note(f"DIRECTIVES live channel on {self.directives_path} "
                  f"(consumed offset {self.channel.source.offset}; "
                  "append JSON lines to redirect - see README)")

    def service_directives(self) -> str:
        """"ok" to proceed, "stop" when a stop directive landed.
        Called at phase boundaries and between executor rounds."""
        if self.channel is None or self.emu is None:
            return "ok"
        return self.channel.service()

    def _directive_frame_hook(self) -> None:
        """Mid-phase enforcement of the channel's stop/pause,
        installed as the emulator's frame hook (invoked every 16
        frames, self-throttled to ~4 peeks/s). Atomic leg phases
        have no service point, so without this a stop waits for
        the phase to end - probe182 measured a web Stop
        acknowledged while the run played on for minutes. A
        pending stop raises DirectiveStop, which the Runner
        already treats as a clean halt with a saved state; a
        pending pause blocks here - emulation frozen, the viewer
        still serving - until a resume or stop is appended. The
        peeks never consume: service() handles and audits every
        directive in order at the next service point. While the
        channel itself is executing a goal/quest directive the
        hook stands down; that directive finishes first."""
        ch = self.channel
        if ch is None or getattr(ch, "executing", False):
            return
        now = time.time()
        if now - self._hook_last < 0.25:
            return
        self._hook_last = now
        if ch.stop_requested or (ch.stop_check is not None
                                 and ch.stop_check()):
            raise DirectiveStop("stop requested via the web/"
                                "directive channel (mid-phase)")
        stop, paused = ch.pending_controls()
        if stop:
            raise DirectiveStop("stop directive (mid-phase)")
        if not paused:
            return
        self.note("DIRECTIVE pause - holding mid-phase until "
                  "resume/stop")
        while True:
            time.sleep(0.2)
            if ch.stop_requested or (ch.stop_check is not None
                                     and ch.stop_check()):
                raise DirectiveStop("stop while paused (mid-phase)")
            stop, paused = ch.pending_controls()
            if stop:
                raise DirectiveStop("stop directive while paused "
                                    "(mid-phase)")
            if not paused:
                break
        self.note("DIRECTIVE resume - continuing mid-phase")


# ------------------------------------------------------- verify tools

def _badges(ctx: Ctx, *names: str):
    st = ctx.state()
    missing = [n for n in names if n not in st.badges]
    if missing:
        return False, f"badges {sorted(st.badges)} missing {missing}"
    return True, f"badges={sorted(st.badges)}"


def _bag_has(ctx: Ctx, item: int, label: str):
    n = rr._bag_count(ctx.emu, item)
    return (n >= 1), f"{label} x{n}"


def _party_species(ctx: Ctx, species: int):
    st = ctx.state()
    for m in st.party:
        if m.species_id == species:
            return m
    return None


def _map_is(ctx: Ctx, *names: str):
    st = ctx.state()
    ids = {ctx.world.map_id(n) for n in names}
    here = ctx.world.map_name(st.map_id)
    return (st.map_id in ids), f"map={here} ({st.x},{st.y})"


# ------------------------------------------------------ opening loop

def _opening_loop(ctx: Ctx, want_badges: set, max_rounds: int = 800) -> bool:
    """run_real.main()'s executor-round loop, parameterised by the
    badge set to stop at. Scene hooks fire exactly as in main():
    parcel handover in Oak's Lab, Brock in Pewter Gym, the fossil on
    Mt. Moon B2F, Misty in Cerulean Gym."""
    emu, ex, memory = ctx.emu, ctx.ex, ctx.memory
    world = ctx.world
    gym = world.map_id("CeruleanGym")
    flags = {"handover": False, "brock": False,
             "fossil": False, "misty": False}
    for round_no in range(max_rounds):
        if ctx.service_directives() == "stop":
            raise DirectiveStop("stop directive during the opening loop")
        st = emu.read_state()
        if want_badges <= set(st.badges):
            return True
        result = ex.run(max_goals=1)
        st = emu.read_state()
        ctx.note(f"  round {round_no}: {result.status} at "
                 f"{world.map_name(st.map_id)} ({st.x},{st.y}) "
                 f"badges={sorted(st.badges)}")
        if want_badges <= set(st.badges):
            return True
        delivered = any(
            e.get("goal") == "goto:40:None"
            and "Deliver the parcel" in e.get("reason", "")
            and "error" not in e and "problems" not in e
            for e in result.log)
        if delivered and not flags["handover"] \
                and st.map_id == rr.MAP_OAKS_LAB:
            flags["handover"] = bool(rr.deliver_parcel_scene(emu, ex))
            ctx.note(f"  parcel handover scene: {flags['handover']}")
            st = emu.read_state()
        if not flags["brock"] and st.map_id == rr.MAP_PEWTER_GYM \
                and "Boulder" not in st.badges:
            try:
                flags["brock"] = bool(rr.fight_brock(emu, ex))
            except Exception as exc:  # keep the loop's shape; verify rules
                ctx.note(f"  fight_brock raised {exc!r}")
                flags["brock"] = False
            st = emu.read_state()
        if not flags["fossil"] and st.map_id == rr.MAP_MT_MOON_B2F:
            try:
                flags["fossil"] = bool(rr.take_fossil_scene(emu, ex))
            except Exception as exc:
                ctx.note(f"  take_fossil_scene raised {exc!r}")
                flags["fossil"] = False
            st = emu.read_state()
        if not flags["misty"] and st.map_id == gym \
                and "Cascade" not in st.badges:
            try:
                flags["misty"] = bool(rr.fight_misty(emu, ex))
            except Exception as exc:
                ctx.note(f"  fight_misty raised {exc!r}")
                flags["misty"] = False
            st = emu.read_state()
        if want_badges <= set(st.badges):
            return True
        if result.status in ("stuck", "blocked"):
            emu.wait_free()
            if result.log:
                goal_key = result.log[-1].get("goal")
                if goal_key:
                    memory.forgive(goal_key)
    return want_badges <= set(emu.read_state().badges)


# ----------------------------------------------------- journey glues
# The two segments the storyline probes drove from intermediate
# checkpoints rather than one ported function. Assembled here from
# ported primitives and the legs' documented anchor cells
# (docs/supervisor-training.md sections 23-24). Bounded throughout:
# any anchor mismatch returns False and the runner stops loudly.

def _settle(ctx: Ctx, ticks: int = 30) -> None:
    ctx.emu.tick(ticks)
    for _ in range(6):
        if not ctx.emu.read_state().in_battle:
            break
        ctx.emu.wait_free()
        ctx.emu.tick(30)


def _step(ctx: Ctx, map_id: int, cell, expect_maps=None) -> bool:
    ok = rr._step_to_live(ctx.emu, ctx.ex, map_id, cell[0], cell[1],
                          max_steps=400)
    _settle(ctx)
    if expect_maps is not None:
        return ctx.state().map_id in expect_maps
    return bool(ok)


def glue_fuchsia_to_cerulean(ctx: Ctx) -> bool:
    """Fly leg, part 1: Fuchsia -> Seafoam ladder transit -> Cinnabar
    -> Pallet -> Mt. Moon -> Cerulean PC (the section-24 transit;
    seafoam_crossing cannot be re-run - its boulder checks assume a
    pre-cascade cave)."""
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    fuchsia = world.map_id("FuchsiaCity")
    fpc = world.map_id("FuchsiaPokecenter")
    r19 = world.map_id("Route19")
    r20 = world.map_id("Route20")
    sf1 = world.map_id("SeafoamIslands1F")
    b1f = world.map_id("SeafoamIslandsB1F")
    b2f = world.map_id("SeafoamIslandsB2F")
    b3f = world.map_id("SeafoamIslandsB3F")
    b4f = world.map_id("SeafoamIslandsB4F")
    if ctx.state().map_id == fpc:
        if not rr._hop_ride(emu, ex, ["FuchsiaCity"]):
            return False
    if ctx.state().map_id != fuchsia:
        return False
    if not rr.surf_to(emu, ex, r19):
        return False
    if not rr.surf_to(emu, ex, r20):
        return False
    # Ashore on the north plateau, in the west door (as the crossing's
    # first leg does it).
    if not rr._surf_walk_to(emu, ex, r20, (48, 5)):
        return False
    _settle(ctx)
    if ctx.state().map_id != sf1:
        return False
    # Ladder transit, section-24 anchors.
    if not _step(ctx, sf1, (7, 5), {b1f}):
        return False
    # B1F west cross (run5b): the model's direct path climbs
    # the row-3/row-4 ledge (one-way, down only) and the
    # executor stalls on it; the live route runs south
    # around the basin and up the west corridor (live-BFS
    # verified from the stuck state).
    if not _step(ctx, b1f, (5, 10)):
        return False
    if not _step(ctx, b1f, (3, 10)):
        return False
    if not _step(ctx, b1f, (3, 3)):
        return False
    if not _step(ctx, b1f, (3, 2)):
        return False
    if not _step(ctx, b1f, (4, 2), {b2f}):
        return False
    # Step off the landing and back on to ride the ladder back up.
    rr._step_to_live(emu, ex, b2f, 5, 4, max_steps=60)
    _settle(ctx)
    if not _step(ctx, b2f, (5, 3), {b1f}):
        return False
    # B1F east cross (run5b): the model's north-strip path
    # uses (10, 3), a wall live; the live route drops the
    # ledge to the west platform, rounds the south basin
    # and climbs the east columns to the (13, 7) ladder
    # (live-BFS verified).
    for cell in ((3, 3), (3, 10), (7, 14), (9, 14),
                 (9, 10), (9, 8), (13, 8)):
        if not _step(ctx, b1f, cell):
            return False
    if not _step(ctx, b1f, (13, 7), {b2f}):
        return False
    # B2F south cross (run5b): the direct x5 column is
    # blocked live at (5, 11); the live route detours via
    # the x6 column (live-BFS verified).
    for cell in ((6, 10), (6, 12), (5, 12)):
        if not _step(ctx, b2f, cell):
            return False
    if not _step(ctx, b2f, (5, 13), {b3f}):
        return False
    # B3F east cross (run5b): row 7 is blocked live east
    # of (12, 7); the live route runs along row 6 (BFS
    # verified). The same-map expect of _step would mask a
    # short walk, so the final cell is asserted directly.
    if not _step(ctx, b3f, (12, 6)):
        return False
    if not _step(ctx, b3f, (15, 6)):
        return False
    rr._step_to_live(emu, ex, b3f, 15, 7, max_steps=60)
    _settle(ctx)
    st = ctx.state()
    if st.map_id != b3f or (st.x, st.y) != (15, 7):
        return False
    if not rr._surf_board(emu, "down"):
        return False
    _settle(ctx, 120)
    # Exit east exactly as seafoam_crossing does (run5b:
    # the B4F detour in the original glue draft was wrong -
    # (23, 9) is a B3F surf cell and the east ladders climb
    # straight from B3F).
    st = ctx.state()
    if st.map_id != b3f or (st.x, st.y) != (15, 8):
        return False
    if not rr._surf_walk_to(emu, ex, b3f, (23, 9)):
        return False
    if not rr._surf_walk_to(emu, ex, b3f, (25, 14)):
        return False
    _settle(ctx)
    st = ctx.state()
    if st.map_id != b2f or (st.x, st.y) != (25, 14):
        return False
    if not _step(ctx, b2f, (25, 11), {b1f}):
        return False
    if not _step(ctx, b1f, (23, 15), {sf1}):
        return False
    if not _step(ctx, sf1, (26, 17), {r20}):
        # Door cell reached but warp not taken: press out east.
        for _ in range(6):
            if ctx.state().map_id == r20:
                break
            emu.press("right")
            _settle(ctx)
    if ctx.state().map_id != r20:
        return False
    if not rr.surf_to(emu, ex, world.map_id("CinnabarIsland")):
        return False
    if not rr.surf_to(emu, ex, world.map_id("PalletTown")):
        return False
    hops = ["Route1", "ViridianCity", "Route2", "ViridianForest",
            "PewterCity", "Route3", "MtMoon1F", "MtMoonB1F",
            "MtMoonB2F", "Route4", "CeruleanCity", "CeruleanPokecenter"]
    if not rr._hop_ride(emu, ex, hops):
        return False
    rr.heal_at_pokecenter(emu, ex, world.map_id("CeruleanPokecenter"))
    # heal_at_pokecenter leaves by the exit mat (its
    # documented contract); the phase ends INSIDE the
    # center, so step back in (run5b).
    if ctx.state().map_id != world.map_id("CeruleanPokecenter"):
        rr._hop_ride(emu, ex, ["CeruleanPokecenter"])
    return ctx.state().map_id == world.map_id("CeruleanPokecenter")


def glue_cerulean_to_snorlax(ctx: Ctx) -> bool:
    """Fly leg, part 2: Cerulean -> R9/R10 -> Rock Tunnel ->
    Lavender -> Underground Path -> Celadon -> R16 stance (27, 10),
    where snorlax_catch takes over."""
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    cerpc = world.map_id("CeruleanPokecenter")
    r10pc = world.map_id("RockTunnelPokecenter")
    r16 = world.map_id("Route16")
    # traverse_rock_tunnel hard-gates on a Repel at entry
    # (use_repel); the runner's bag can be out of them by
    # now (run5b: 0 at the bicycle checkpoint). Stock up at
    # the Cerulean Mart before departing.
    if rr._bag_count(emu, rr.ITEM_REPEL) < 3:
        cmart = world.map_id("CeruleanMart")
        if not rr._hop_ride(emu, ex, ["CeruleanMart"]):
            return False
        rr.buy_mart_item(
            emu, ex, cmart,
            rr.CERULEAN_MART_LIST.index(rr.ITEM_REPEL),
            rr.ITEM_REPEL, 5)
        if rr._bag_count(emu, rr.ITEM_REPEL) < 1:
            return False
    if ctx.state().map_id == cerpc:
        if not rr._hop_ride(emu, ex, ["CeruleanCity"]):
            return False
    if not rr._hop_ride(emu, ex, ["Route9", "Route10"]):
        return False
    if not rr._hop_ride(emu, ex, ["RockTunnelPokecenter"]):
        return False
    rr.heal_at_pokecenter(emu, ex, r10pc)
    if not rr.traverse_rock_tunnel(emu, ex):
        return False
    hops = ["Route8", "UndergroundPathRoute8",
            "UndergroundPathWestEast", "UndergroundPathRoute7",
            "Route7", "CeladonPokecenter"]
    if not rr._hop_ride(emu, ex, hops):
        return False
    # snorlax_catch needs a sleep move in the party. The
    # runner's party has none (its Oddish is Lv17, its
    # Lapras Lv15 - Sleep Powder/Sing both one band away,
    # and learning either would need a forbidden move
    # replacement), but its box holds a Lv23 Exeggcute
    # (species 12) with Hypnosis: swap it for the Goldeen
    # spare (species 118) at this PC (run5b).
    _sleep_moves = (79, 47, 95)
    st = ctx.state()
    if not any(mv in _sleep_moves
               for mon in st.party for mv in mon.moves):
        celpc = world.map_id("CeladonPokecenter")
        # Box 1 is FULL (20 mons - the Dratini filled it),
        # so a straight swap is refused ("Oops! This Box
        # is full"). Shuffle via box 2: change box, deposit
        # Goldeen there, change back, withdraw Exeggcute.
        # Box 1 ends at 19, leaving room for the Snorlax.
        if not rr.pc_change_box(emu, ex, celpc, 2):
            return False
        if not rr.pc_deposit_mon(emu, ex, celpc, 118):
            return False
        if not rr.pc_change_box(emu, ex, celpc, 1):
            return False
        if not rr.pc_withdraw_mon(emu, ex, celpc, 12):
            return False
        st = ctx.state()
        if not any(mv in _sleep_moves
                   for mon in st.party for mv in mon.moves):
            return False
    rr.heal_at_pokecenter(emu, ex, world.map_id("CeladonPokecenter"))
    # The stance is EAST of the Snorlax body (26, 10), and
    # R16's east edge joins Celadon City: approach from
    # Celadon walking west along the row-10 corridor (the
    # section-24 route; from the gate side the body itself
    # blocks the corridor - run5b).
    if not rr._hop_ride(emu, ex, ["Route16"]):
        return False
    if not _step(ctx, r16, (27, 10), {r16}):
        return False
    st = ctx.state()
    return (st.x, st.y) == (27, 10)


def glue_teach_fly(ctx: Ctx) -> bool:
    """Fly leg, part 3 (probe161's teachfly segment): out of the Fly
    House, through the R16 Cut tree, ride to Celadon PC, teach Fly
    to the boxed Pidgey, fly to Fuchsia."""
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    house = world.map_id("Route16FlyHouse")
    r16 = world.map_id("Route16")
    celpc = world.map_id("CeladonPokecenter")
    celadon = world.map_id("CeladonCity")
    if ctx.state().map_id != house:
        return False
    if not rr._step_to_live(emu, ex, house, 2, 6, max_steps=120):
        return False
    for _ in range(8):
        if ctx.state().map_id == r16:
            break
        emu.press("down")
    _settle(ctx)
    if ctx.state().map_id != r16:
        return False
    # West -> east across R16 (run5b): the direct walk to
    # (27, 10) stalls at the gate's west face - the two
    # segments join only through the gate's NORTH corridor
    # and the (34, 9) Cut tree (the fly-house route in
    # reverse). Cross explicitly.
    gate = world.map_id("Route16Gate1F")
    if not rr._step_to_live(emu, ex, r16, 16, 5,
                            max_steps=300):
        return False
    for _ in range(8):
        if ctx.state().map_id == gate:
            break
        emu.press("right")
        _settle(ctx)
    if ctx.state().map_id != gate:
        return False
    if not rr._step_to_live(emu, ex, gate, 6, 2,
                            max_steps=200):
        return False
    for _ in range(8):
        if ctx.state().map_id == r16:
            break
        emu.press("right")
        _settle(ctx)
    if ctx.state().map_id != r16:
        return False
    if not rr._step_to_live(emu, ex, r16, 34, 8,
                            max_steps=300):
        return False
    ex._cut_tree(r16, (34, 9))
    st = ctx.state()
    if (st.x, st.y) != (34, 9):
        return False
    if not rr._step_to_live(emu, ex, r16, 27, 10,
                            max_steps=300):
        return False
    if not rr._ride_battling(emu, ex, celpc):
        return False
    if rr._party_index_of(emu, rr.SPECIES_PIDGEY) is None:
        # teach_fly's internal swap deposits Diglett; the
        # runner's party has none, and box 1 is full again
        # (the Snorlax). Shuffle via box 2, depositing the
        # Exeggcute (its sleeper job is done) (run5b).
        if not rr.pc_change_box(emu, ex, celpc, 2):
            return False
        if not rr.pc_deposit_mon(emu, ex, celpc, 12):
            return False
        if not rr.pc_change_box(emu, ex, celpc, 1):
            return False
        if not rr.pc_withdraw_mon(emu, ex, celpc,
                                  rr.SPECIES_PIDGEY):
            return False
    if not rr.teach_fly(emu, ex, celpc):
        return False
    st = ctx.state()
    if st.map_id == celpc:
        if not rr._step_to_live(emu, ex, celpc, 4, 6, max_steps=120):
            return False
        for _ in range(8):
            if ctx.state().map_id == celadon:
                break
            emu.press("down")
        _settle(ctx)
    return bool(rr.fly_to(emu, ex, "FUCHSIA CITY"))


# --------------------------------------------------------- phases

@dataclass
class Phase:
    name: str
    title: str
    run: Callable[[Ctx], object]
    verify: Optional[Callable[[Ctx], tuple]] = None


def _v_party_move(ctx: Ctx, species: int, move: int, label: str):
    m = _party_species(ctx, species)
    if m is None:
        return False, f"{label}: species 0x{species:02x} not in party"
    return (move in m.moves), f"{label}: moves={m.moves}"


def _v_party_level(ctx: Ctx, species: int, min_level: int, label: str):
    m = _party_species(ctx, species)
    if m is None:
        return False, f"{label}: species 0x{species:02x} not in party"
    return (m.level >= min_level), f"{label}: Lv{m.level}"


def _v_owned(ctx: Ctx, species: int, label: str):
    if _party_species(ctx, species) is not None:
        return True, f"{label}: in party"
    try:
        boxed = rr._box_species(ctx.emu)
    except Exception as exc:
        return False, f"{label}: box read failed {exc!r}"
    return (species in boxed), f"{label}: box={len(boxed)} species"


def _ph_intro(ctx: Ctx):
    rr.boot_and_intro(ctx.emu, ctx.player, ctx.rival)
    return True


def _v_intro(ctx: Ctx):
    st = ctx.state()
    return (st.map_id == rr.MAP_REDS_HOUSE_2F), \
        f"map={ctx.world.map_name(st.map_id)}"


def _ph_starter(ctx: Ctx):
    rr.trigger_oak_intercept(ctx.emu, ctx.ex)
    rr.pick_starter(ctx.emu, ctx.ex, "squirtle")
    ctx.memory.record_visit(rr.MAP_OAKS_LAB)
    return True


def _v_starter(ctx: Ctx):
    st = ctx.state()
    if not st.party:
        return False, "party empty"
    first = st.party[0]
    return (first.species_id == SPECIES_SQUIRTLE), \
        f"starter species=0x{first.species_id:02x} Lv{first.level}"


def _ph_vermilion(ctx: Ctx):
    """Executor rounds until one ends in Cerulean with the Cascade
    Badge (run_real.main's eastward trigger), then the ported leg."""
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    cer = world.map_id("CeruleanCity")
    cerpc = world.map_id("CeruleanPokecenter")
    # The trigger set must include the gym itself: the cascade phase
    # leaves the player standing inside CeruleanGym, and the executor
    # rounds meant to bridge the gap propose the Thunder goal, which
    # the validator blocks (the world model's tile journey south is
    # Cut-gated) - so the player never steps out and a city-only
    # trigger never fires (probe181 soak, run stopped at this phase).
    # eastward's own first ride (to the Pokecenter) exits the gym
    # without any gated journey, verified live from the gym door.
    gym = world.map_id("CeruleanGym")
    for _ in range(60):
        if ctx.service_directives() == "stop":
            raise DirectiveStop("stop directive during the Vermilion loop")
        st = emu.read_state()
        if "Cascade" in st.badges and st.map_id in (cer, cerpc, gym):
            if rr.eastward_from_cerulean(emu, ex):
                break
        result = ex.run(max_goals=1)
        st = emu.read_state()
        if "Cascade" in st.badges and st.map_id in (cer, cerpc, gym):
            if rr.eastward_from_cerulean(emu, ex):
                break
        if result.status in ("stuck", "blocked"):
            emu.wait_free()
    else:
        return False
    return rr.vermilion_leg(emu, ex)


def _ph_hideout(ctx: Ctx):
    if not rr.rocket_hideout(ctx.emu, ctx.ex):
        return False
    return rr.beat_giovanni_hq(ctx.emu, ctx.ex)


def _ph_fuchsia(ctx: Ctx):
    emu, ex = ctx.emu, ctx.ex
    if not rr.fuchsia_road(emu, ex):
        return False
    if not rr.safari_zone_hms(emu, ex):
        return False
    if not rr.give_teeth_get_strength(emu, ex):
        return False
    return rr.beat_koga(emu, ex)


def _ph_lapras_surf(ctx: Ctx):
    """The probe155 replay call, verbatim: make bag room (TM24/29/46
    to the PC), deposit Nidoran-M, withdraw Lapras, teach HM03."""
    emu, ex = ctx.emu, ctx.ex
    for tm in (rr.ITEM_TM24, rr.ITEM_TM29, rr.ITEM_TM46):
        if rr._bag_count(emu, tm):
            rr.deposit_item(emu, ex, rr.MAP_FUCHSIA_PC, tm)
    # The probe's party carried a spare Nidoran-M to
    # deposit; the runner's party does not - its spare
    # is the Lv13 species-48 mon, which takes the same
    # role (run5b).
    dep = rr.SPECIES_NIDORAN_M
    if rr._party_index_of(emu, dep) is None:
        dep = 48
    return rr.teach_hm_to_boxed(
        emu, ex, rr.MAP_FUCHSIA_PC, dep,
        rr.SPECIES_LAPRAS, rr.ITEM_HM03_SURF, rr.MOVE_SURF,
        rr._heal_fuchsia_pc)


def _ph_safari_hunt(ctx: Ctx):
    return rr.safari_rare_hunt(ctx.emu, ctx.ex,
                                ["east", "north", "east", "north"])


def _ph_mansion_blaine(ctx: Ctx):
    if not rr.mansion_secret_key(ctx.emu, ctx.ex):
        return False
    return rr.beat_blaine(ctx.emu, ctx.ex)


def _v_super_rod(ctx: Ctx):
    ok1, e1 = _bag_has(ctx, rr.ITEM_SUPER_ROD, "Super Rod")
    ok2, e2 = _bag_has(ctx, rr.ITEM_BIKE_VOUCHER, "Bike Voucher")
    return (ok1 and ok2), f"{e1}; {e2}"


def _ph_dratini(ctx: Ctx):
    # safari_dratini returns a plain bool (the probe-era
    # (ok, log) tuple did not survive the port); pass a
    # log list in for the notes (run5b).
    log = []
    ok = rr.safari_dratini(ctx.emu, ctx.ex, log)
    for line in log[-6:]:
        ctx.note(f"  dratini: {line}")
    return ok


def _ensure_snorlax_sleeper(ctx: Ctx) -> bool:
    """snorlax_catch needs a sleep move in the party; if
    there is none, detour to the Celadon PC, shuffle the
    boxed Exeggcute (Hypnosis) in for the Goldeen spare
    via box 2 (box 1 is full), heal, and return to the
    Route 16 stance (27, 10). No-op when a sleeper is
    already in the party (the snorlax-journey glue also
    performs this swap on fresh runs)."""
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    sleep_moves = (79, 47, 95)
    st = ctx.state()
    if any(mv in sleep_moves
           for mon in st.party for mv in mon.moves):
        return True
    celpc = world.map_id("CeladonPokecenter")
    if not rr._hop_ride(emu, ex, ["CeladonPokecenter"]):
        return False
    if not rr.pc_change_box(emu, ex, celpc, 2):
        return False
    if not rr.pc_deposit_mon(emu, ex, celpc, 118):
        return False
    if not rr.pc_change_box(emu, ex, celpc, 1):
        return False
    if not rr.pc_withdraw_mon(emu, ex, celpc, 12):
        return False
    rr.heal_at_pokecenter(emu, ex, celpc)
    if not rr._hop_ride(emu, ex, ["Route16"]):
        return False
    if not _step(ctx, world.map_id("Route16"), (27, 10),
                 {world.map_id("Route16")}):
        return False
    st = ctx.state()
    return (st.x, st.y) == (27, 10) and any(
        mv in sleep_moves for mon in st.party
        for mv in mon.moves)


def _ensure_great_balls(ctx: Ctx, want: int = 10) -> bool:
    """snorlax_catch throws Great Balls first; the runner
    reaches Route 16 with only ~3, and a multi-throw catch
    (sleep cycles, broke-frees) can burn them all and fall
    to the KO fallback. Stock up at the Celadon Dept Store
    2F (floor-chained rides, the celadon_leg pattern) and
    return to the stance."""
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    if rr._bag_count(emu, rr.ITEM_GREAT_BALL) >= want:
        return True
    celpc = world.map_id("CeladonPokecenter")
    mart2f = world.map_id("CeladonMart2F")
    if not rr._hop_ride(emu, ex, ["CeladonMart1F",
                                  "CeladonMart2F"]):
        return False
    rr.buy_mart_item(emu, ex, mart2f, 0, rr.ITEM_GREAT_BALL,
                     want, stand=(5, 5), face="up")
    if not rr._hop_ride(emu, ex, ["CeladonMart1F",
                                  "CeladonPokecenter"]):
        return False
    rr.heal_at_pokecenter(emu, ex, celpc)
    if not rr._hop_ride(emu, ex, ["Route16"]):
        return False
    r16 = world.map_id("Route16")
    if not _step(ctx, r16, (27, 10), {r16}):
        return False
    st = ctx.state()
    return (st.x, st.y) == (27, 10) and \
        rr._bag_count(emu, rr.ITEM_GREAT_BALL) >= 6


def _ph_fly_house(ctx: Ctx):
    """route16_fly_house's caller duty (its docstring):
    bag room first - the girl's HM02 is refused at a full
    20-stack bag. The runner has no TM stacks left to
    deposit, so item 0x2A (the Helix Fossil - never used
    by the run; route22_prep deposits it for the same
    reason) goes into the Celadon PC instead (run5b)."""
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    if emu.pb.memory[rr.ADDR_NUM_BAG_ITEMS] >= 20:
        celpc = world.map_id("CeladonPokecenter")
        if not rr._hop_ride(emu, ex, ["CeladonPokecenter"]):
            return False
        if not rr.pc_deposit_item(emu, ex, celpc, 0x2A):
            return False
        rr.heal_at_pokecenter(emu, ex, celpc)
        if not rr._hop_ride(emu, ex, ["Route16"]):
            return False
    return rr.route16_fly_house(emu, ex)


def _ph_league_assemble(ctx: Ctx):
    """league_assemble opens with fly_to(Viridian), but
    league_grind's heal trips end INSIDE the Mansion
    (they re-enter after healing), where Fly is refused.
    Step out to Cinnabar first (run5b)."""
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    if emu.read_state().map_id == \
            world.map_id("PokemonMansion1F"):
        # The exit walk itself can trigger a wild Mansion
        # encounter that races the door (run5b): clear and
        # retry until the player is out on Cinnabar.
        for _ in range(4):
            if emu.read_state().in_battle:
                rr._clear_wild_battle(emu)
            if rr._exit_mansion(emu, ex):
                break
            rr._clear_wild_battle(emu)
        else:
            return False
    return rr.league_assemble(emu, ex)


def _ph_snorlax(ctx: Ctx):
    if not _ensure_snorlax_sleeper(ctx):
        ctx.note("  snorlax: sleeper swap detour failed")
        return False
    if not _ensure_great_balls(ctx):
        ctx.note("  snorlax: great-ball stock-up failed")
        return False
    res = rr.snorlax_catch(ctx.emu, ctx.ex)
    ctx.note(f"  snorlax_catch -> {res}")
    return res == "caught"


def _ph_prep_grind(ctx: Ctx):
    emu, ex, world = ctx.emu, ctx.ex, ctx.world
    # route22_prep asserts a 17-stack bag after its three
    # key-item deposits; the runner carries one extra
    # stack, so deposit the Card Key first (dead weight
    # after Silph Co) (run5b).
    if len(rr._bag_items(emu)) >= 20 and \
            rr._bag_count(emu, rr.ITEM_CARD_KEY) >= 1:
        pc = world.map_id("ViridianPokecenter")
        if rr._ride_or_cross(emu, ex, pc):
            rr.deposit_item(emu, ex, pc, rr.ITEM_CARD_KEY)
    spend = rr.route22_prep(ctx.emu, ctx.ex)
    if spend is None or spend is False:
        return False
    ctx.note(f"  route22_prep spend={spend}")
    rr.mansion_grind(ctx.emu, ctx.ex)
    return True


def _v_prep_grind(ctx: Ctx):
    ok1, e1 = _v_party_level(ctx, rr.SPECIES_BLASTOISE, 66, "Blastoise")
    ok2, e2 = _v_party_level(ctx, rr.SPECIES_ARCANINE, 48, "Arcanine")
    return (ok1 and ok2), f"{e1}; {e2}"


def _v_rival2(ctx: Ctx):
    return bool(rr._event_flag(ctx.emu, rr.EV_BEAT_RIVAL2_R22)), \
        "EV_BEAT_RIVAL2_R22"


def _ph_victory_road(ctx: Ctx):
    if not rr.route23_passage(ctx.emu, ctx.ex):
        return False
    return rr.victory_road(ctx.emu, ctx.ex)


def _v_league_grind(ctx: Ctx):
    parts = [
        _v_party_level(ctx, rr.SPECIES_LAPRAS, 50, "Lapras"),
        _v_party_level(ctx, rr.SPECIES_SNORLAX, 48, "Snorlax"),
        _v_party_level(ctx, rr.SPECIES_ARCANINE, 52, "Arcanine"),
    ]
    return all(p[0] for p in parts), "; ".join(p[1] for p in parts)


def build_phases() -> list:
    """The phase table: storyline order (docs sections 1-28), each
    phase a ported run_real function or a documented glue above."""
    B = lambda *n: (lambda ctx: _badges(ctx, *n))  # noqa: E731
    M = lambda *n: (lambda ctx: _map_is(ctx, *n))   # noqa: E731
    return [
        Phase("intro", "Boot, Oak intro, naming (VLAD/GARY)",
              _ph_intro, _v_intro),
        Phase("starter", "Oak intercept, Squirtle, first rival fight",
              _ph_starter, _v_starter),
        Phase("boulder", "Parcel, Pokedex, Viridian Forest, Brock",
              lambda ctx: _opening_loop(ctx, {"Boulder"}),
              B("Boulder")),
        Phase("cascade", "Mt. Moon + Helix Fossil, Misty",
              lambda ctx: _opening_loop(ctx, {"Boulder", "Cascade"}),
              B("Cascade")),
        Phase("vermilion", "S.S. Anne, Cut (Oddish), Diglett, Surge",
              _ph_vermilion, B("Thunder")),
        Phase("rock-tunnel", "Flash (Voltorb), Rock Tunnel, Lavender",
              lambda ctx: rr.rock_tunnel_leg(ctx.emu, ctx.ex),
              M("LavenderTown")),
        Phase("celadon", "Growlithe, Fire Stone -> Arcanine, Erika",
              lambda ctx: rr.celadon_leg(ctx.emu, ctx.ex),
              B("Rainbow")),
        Phase("hideout", "Rocket Hideout, Giovanni HQ, Silph Scope",
              _ph_hideout,
              lambda ctx: _bag_has(ctx, rr.ITEM_SILPH_SCOPE,
                                   "Silph Scope")),
        Phase("tower", "Pokemon Tower, Mr. Fuji, Poke Flute",
              lambda ctx: rr.pokemon_tower(ctx.emu, ctx.ex),
              lambda ctx: _bag_has(ctx, rr.ITEM_POKE_FLUTE,
                                   "Poke Flute")),
        Phase("gates", "Saffron gate guards (drinks)",
              lambda ctx: rr.saffron_gates(ctx.emu, ctx.ex),
              M("SaffronCity")),
        Phase("silph", "Silph Co.: Card Key, rival, Lapras, Giovanni, "
              "Master Ball",
              lambda ctx: rr.silph_co(ctx.emu, ctx.ex),
              lambda ctx: _bag_has(ctx, rr.ITEM_MASTER_BALL,
                                   "Master Ball")),
        Phase("sabrina", "Sabrina (psychic answer: Arcanine's Bite)",
              lambda ctx: rr.beat_sabrina(ctx.emu, ctx.ex),
              B("Marsh")),
        Phase("dojo", "Fighting Dojo - Hitmonlee (Vlad's pick)",
              lambda ctx: rr.fighting_dojo(ctx.emu, ctx.ex,
                                           "hitmonlee"),
              lambda ctx: _v_owned(ctx, rr.SPECIES_HITMONLEE,
                                   "Hitmonlee")),
        Phase("fuchsia", "Cycling Road south, Safari HMs, teeth, Koga",
              _ph_fuchsia, B("Soul")),
        Phase("lapras-surf", "Teach HM03 Surf to Lapras (boxed swap)",
              _ph_lapras_surf,
              lambda ctx: _v_party_move(ctx, rr.SPECIES_LAPRAS,
                                        rr.MOVE_SURF, "Lapras Surf")),
        Phase("safari-hunt", "Safari rare hunt (Paras..Kangaskhan)",
              _ph_safari_hunt, M("FuchsiaPokecenter", "FuchsiaCity")),
        Phase("teach-strength", "Teach HM04 Strength to Lapras",
              lambda ctx: rr.teach_strength(ctx.emu, ctx.ex),
              lambda ctx: _v_party_move(ctx, rr.SPECIES_LAPRAS,
                                        rr.MOVE_STRENGTH,
                                        "Lapras Strength")),
        Phase("seafoam", "Seafoam boulder cascade to Cinnabar",
              lambda ctx: rr.seafoam_crossing(ctx.emu, ctx.ex),
              M("CinnabarIsland")),
        Phase("mansion-blaine", "Mansion Secret Key, Blaine",
              _ph_mansion_blaine, B("Volcano")),
        Phase("super-rod", "Bike Voucher detour, Super Rod (Fuchsia)",
              lambda ctx: rr.super_rod_run(ctx.emu, ctx.ex),
              _v_super_rod),
        Phase("dratini", "Safari fishing: Dratini (+ Chansey on exit)",
              _ph_dratini,
              lambda ctx: _v_owned(ctx, 0x58, "Dratini")),
        Phase("fly-journey", "GLUE: Seafoam transit, Cinnabar, "
              "Pallet, Mt. Moon, Cerulean",
              glue_fuchsia_to_cerulean, M("CeruleanPokecenter")),
        Phase("bicycle", "Bike Voucher -> Bicycle (Cerulean)",
              lambda ctx: rr.bicycle_exchange(ctx.emu, ctx.ex),
              lambda ctx: _bag_has(ctx, rr.ITEM_BICYCLE, "Bicycle")),
        Phase("snorlax-journey", "GLUE: R9/R10, Rock Tunnel, "
              "Underground Path, Celadon, R16 stance",
              glue_cerulean_to_snorlax, M("Route16")),
        Phase("snorlax", "Route 16 Snorlax - CATCH (never Master Ball)",
              _ph_snorlax,
              lambda ctx: _v_owned(ctx, rr.SPECIES_SNORLAX, "Snorlax")),
        Phase("fly-house", "Route 16 Fly House - HM02 Fly",
              _ph_fly_house,
              lambda ctx: _bag_has(ctx, rr.ITEM_HM02_FLY, "HM02")),
        Phase("teach-fly", "GLUE: Cut tree, Celadon PC, Fly on "
              "Pidgey, fly to Fuchsia",
              glue_teach_fly, M("FuchsiaCity")),
        Phase("viridian-gym", "Fly to Viridian, Giovanni, Earth Badge",
              lambda ctx: rr.viridian_gym(ctx.emu, ctx.ex),
              B("Earth")),
        Phase("r22-prep-grind", "Stock-up + Mansion grind "
              "(Blastoise 66, Arcanine 48)",
              _ph_prep_grind, _v_prep_grind),
        Phase("r22-rival", "Route 22 rival, second attempt profile",
              lambda ctx: rr.route22_rival(ctx.emu, ctx.ex),
              _v_rival2),
        Phase("victory-road", "Route 23 badge gates, Victory Road "
              "(Moltres left alone)",
              _ph_victory_road, M("IndigoPlateau")),
        Phase("league-grind", "League team grind (Lapras 50, "
              "Snorlax 48, Arcanine 52)",
              lambda ctx: rr.league_grind(ctx.emu, ctx.ex),
              _v_league_grind),
        Phase("league-assemble", "Assemble six at Viridian, stock "
              "up, walk to Indigo",
              _ph_league_assemble,
              M("IndigoPlateau", "IndigoPlateauLobby")),
        Phase("elite-four", "Lorelei, Bruno, Agatha, Lance, Champion "
              "- Hall of Fame",
              lambda ctx: rr.elite_four(ctx.emu, ctx.ex),
              M("PalletTown")),
    ]


# --------------------------------------------------- phase recorder

class PhaseRecorder:
    """In-process video capture, one segment per phase ATTEMPT
    (docs S49). The Runner opens a segment when an attempt starts
    and closes it with the attempt's verdict: a winning attempt's
    segment is kept, a failed/aborted attempt's is deleted - so
    the segments on disk are exactly the winning run of the game,
    in storyline order, and assemble_recording.py only has to
    concatenate them. Failed attempts still land in frames.jsonl
    (won=false, segment=null): the assembly's honesty record.

    Capture rides the emulator's frame hook (Ctx._frame_hook,
    invoked every 16 emulator frames): when the emulator's frame
    counter passes the next due frame, the current screen is
    written to the segment's ffmpeg as one output frame. Kept
    frames are therefore 1-in-`every` emulator frames (default
    64), encoded at `fps` (60) - a uniform ~64x time-lapse, no
    per-segment speed tricks. The Game Boy screen is 160x144 by
    hardware; segments upscale it x`scale` with nearest-neighbour
    so the pixels stay square.

    Frames are counted from pb.frame_count, not hook calls: some
    drivers tick the PyBoy core directly (PyBoyEmulator._step),
    so hook cadence alone would undercount. The due-frame check
    self-corrects on the next hook call - kept spacing is
    `every` frames plus at most one inter-hook gap.

    Multi-process runs (the runner's stop/resume protocol) share
    one record dir: the segment sequence continues from the
    frames.jsonl already on disk, and a later process re-filming
    a phase simply appends its own attempts; assembly picks the
    won record per phase."""

    WIDTH, HEIGHT = 160, 144        # Game Boy screen, hardware-fixed

    def __init__(self, record_dir, every: int = 64, fps: int = 60,
                 scale: int = 5, crf: int = 18, encoder=None):
        self.dir = Path(record_dir)
        self.seg_dir = self.dir / "segments"
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "frames.jsonl"
        self.every = every
        self.fps = fps
        self.scale = scale
        self.crf = crf
        # Test seam: callable(part_path) -> proc with .stdin,
        # .wait(), .returncode. None = the real ffmpeg pipe.
        self._encoder = encoder
        self._seq = self._count_records()
        self._cur: Optional[dict] = None
        meta = self.dir / "recording.json"
        if not meta.exists():
            meta.write_text(json.dumps({
                "every": every, "fps": fps, "scale": scale,
                "crf": crf,
                "frame_size": [self.WIDTH * scale,
                               self.HEIGHT * scale],
                "native_size": [self.WIDTH, self.HEIGHT],
            }, indent=1) + "\n", encoding="utf-8")

    def _count_records(self) -> int:
        try:
            with open(self.log_path, encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())
        except FileNotFoundError:
            return 0

    # -- segment lifecycle (called by the Runner) -------------------
    def begin(self, ctx, index: int, name: str, attempt: int) -> None:
        if self._cur is not None:
            # A begin without an end means the previous attempt's
            # close was lost (should not happen via the Runner);
            # close it as failed rather than leaking the encoder.
            self.end(ctx, False, "superseded by a later begin")
        seq = self._seq
        self._seq += 1
        fname = (f"seg-{seq:03d}-{index + 1:02d}-{name}"
                 f"-a{attempt}.part.mp4")
        part = self.seg_dir / fname
        proc = self._spawn(part)
        fc = ctx.emu.pb.frame_count if ctx.emu is not None else 0
        self._cur = {
            "seq": seq, "phase_index": index, "phase": name,
            "attempt": attempt, "part": part, "proc": proc,
            "kept": 0, "first_fc": fc, "last_fc": fc,
            "next_due": None, "t0": time.time(), "error": "",
        }
        ctx.note(f"RECORD begin phase {index + 1} {name} "
                 f"attempt {attempt + 1} -> segments/{fname} "
                 f"(keep 1-in-{self.every} frames @ {self.fps} fps)")

    def capture(self, ctx) -> None:
        """Frame-hook feed: keep the current screen when the
        emulator's frame counter reaches the next due frame."""
        cur = self._cur
        if cur is None or ctx.emu is None or cur["error"]:
            return
        fc = ctx.emu.pb.frame_count
        if cur["next_due"] is not None and fc < cur["next_due"]:
            return
        try:
            frame = ctx.emu.pb.screen.image.convert("RGB")
            if frame.size != (self.WIDTH, self.HEIGHT):
                frame = frame.resize((self.WIDTH, self.HEIGHT))
            cur["proc"].stdin.write(frame.tobytes())
        except Exception as exc:
            # A dead encoder must not kill the run (the game is
            # the deliverable's other half), but it must be loud:
            # this segment will close as failed at end().
            cur["error"] = f"encoder write failed: {exc!r}"
            ctx.note(f"RECORD ERROR phase {cur['phase']}: "
                     f"{cur['error']}; segment will be discarded")
            return
        cur["kept"] += 1
        cur["last_fc"] = fc
        cur["next_due"] = fc + self.every

    def end(self, ctx, won: bool, note: str = "") -> None:
        cur = self._cur
        if cur is None:
            return
        self._cur = None
        rc = None
        try:
            cur["proc"].stdin.close()
        except Exception:
            pass
        try:
            rc = cur["proc"].wait(timeout=120)
        except Exception as exc:
            note = (note + f"; encoder wait failed: {exc!r}").strip("; ")
        segment = None
        if won and not cur["error"] and rc == 0 and cur["kept"] > 0:
            final = cur["part"].with_name(
                cur["part"].name.replace(".part.mp4", ".mp4"))
            cur["part"].rename(final)
            segment = final.name
        else:
            try:
                cur["part"].unlink()
            except FileNotFoundError:
                pass
            if won:
                why = cur["error"] or f"encoder rc={rc}"
                note = (note + f"; WON attempt's segment lost: "
                        f"{why}").strip("; ")
        record = {
            "seq": cur["seq"],
            "phase_index": cur["phase_index"],
            "phase_no": cur["phase_index"] + 1,
            "phase": cur["phase"],
            "attempt": cur["attempt"],
            # The attempt's verdict, independent of the segment:
            # a won attempt whose segment was lost to an encoder
            # error reads won=true, segment=null, and assembly
            # fails loudly on the missing footage.
            "won": bool(won),
            "kept_frames": cur["kept"],
            "emu_frames": cur["last_fc"] - cur["first_fc"],
            "wall_s": round(time.time() - cur["t0"], 1),
            "segment": segment,
            "note": note,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        ctx.note(f"RECORD end phase {record['phase_no']} "
                 f"{cur['phase']} attempt {cur['attempt'] + 1}: "
                 f"won={record['won']} kept={record['kept_frames']} frames "
                 f"({cur['last_fc'] - cur['first_fc']} emu frames, "
                 f"{record['wall_s']}s wall) segment={segment}")

    def abort(self, ctx) -> None:
        """Close the open segment as lost (a directive stop or a
        hard interruption ended the attempt mid-flight)."""
        self.end(ctx, False, "aborted mid-attempt")

    # -- encoding ---------------------------------------------------
    def _spawn(self, part_path: Path):
        if self._encoder is not None:
            return self._encoder(part_path)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.WIDTH}x{self.HEIGHT}",
            "-r", str(self.fps), "-i", "-",
            "-vf", (f"scale={self.WIDTH * self.scale}:"
                    f"{self.HEIGHT * self.scale}:flags=neighbor"),
            "-c:v", "libx264", "-preset", "veryfast",
            "-crf", str(self.crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(part_path),
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ---------------------------------------------------------- runner

class Runner:
    """Sequences phases with per-phase checkpoints and bounded
    retries. Duck-typed ctx (note/state/save_state/load_state/reboot)
    so the logic is unit-testable without an emulator.

    Diversion durability (docs S47): when a directive diversion
    (goal or quest) COMPLETES at a phase boundary, the live
    state is a new timeline the next phase starts from - so the
    runner writes a fresh checkpoint (<stem>-diverted.state,
    derived from the checkpoint it supersedes) and makes it the
    phase's retry base. Without this, a failed first attempt
    retried from the pre-diversion checkpoint and silently
    erased the diversion (probe185's rewind, docs S46.4)."""

    def __init__(self, ctx, phases, out_dir, max_retries: int = 2,
                 start_index: int = 0, provider=None, recorder=None):
        self.ctx = ctx
        self.phases = phases
        self.out_dir = Path(out_dir)
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.start_index = start_index
        self.last_good: Optional[Path] = None
        self.provider = provider
        # Optional PhaseRecorder (--record, docs S49): opened and
        # closed around every attempt in _run_one; None = no film.
        self.recorder = recorder
        # Set when the halt was a directive stop (a clean, requested
        # halt with a saved state), not a phase failure.
        self.stopped_by_directive = False

    def checkpoint_path(self, index: int) -> Path:
        return self.ckpt_dir / f"{index + 1:02d}-{self.phases[index].name}.state"

    def _stop_requested(self) -> bool:
        return self.provider is not None \
            and self.provider.stop_flag.is_set()

    def _service_directives(self) -> bool:
        """False when a stop directive landed at this boundary.
        (DirectiveStop covers stops raised mid-phase.)"""
        svc = getattr(self.ctx, "service_directives", None)
        if svc is None:
            return True
        return svc() != "stop"

    # -- diversion durability (docs S47) ------------------------------
    def _diversion_len(self) -> int:
        """Completed diversions the ctx has recorded so far.
        Duck-typed: a ctx without the channel's bookkeeping
        (unit-test fakes) simply reports zero."""
        return len(getattr(self.ctx, "diversions", None) or [])

    def _maybe_rebase(self, index: int, before: int) -> None:
        """Re-base phase `index`'s retry checkpoint if the
        boundary service that just ran completed any diversion.
        Only diversions serviced in THIS boundary's window
        count: completions from mid-phase services (opening /
        Vermilion loop rounds) are already inside the running
        phase's own timeline, and its success checkpoint will
        carry them."""
        diversions = (getattr(self.ctx, "diversions", None)
                      or [])[before:]
        if diversions:
            self._rebase_after_diversion(index, diversions)

    def diverted_checkpoint_path(self, index: int) -> Path:
        """Where a boundary's post-diversion checkpoint lives:
        the checkpoints dir, named after the checkpoint it
        supersedes (13-dojo.state -> 13-dojo-diverted.state),
        so discovery can rank it as that phase's later truth.
        With no prior checkpoint (a diversion before phase 1
        completes - a fresh boot's boundary), a 00- name keeps
        it ahead of every real phase checkpoint."""
        if self.last_good is not None:
            stem = self.last_good.stem
            if stem.endswith("-diverted"):
                stem = stem[:-len("-diverted")]
            return self.ckpt_dir / f"{stem}-diverted.state"
        return self.ckpt_dir / \
            f"00-{self.phases[index].name}-diverted.state"

    def _audit_rebase(self, index, diversions, checkpoint,
                      superseded, adopted, reason) -> None:
        fn = getattr(self.ctx, "audit_diversion_rebase", None)
        if fn is None:
            return
        fn(phase=self.phases[index].name, checkpoint=checkpoint,
           superseded=superseded, diversions=diversions,
           adopted=adopted, reason=reason)

    def _rebase_after_diversion(self, index: int,
                                diversions: list) -> None:
        """Adopt the post-diversion live state as phase
        `index`'s retry base. The adoption is gated: the live
        state must be sane (not mid-battle, not mid-dialog)
        and the save must succeed BEFORE last_good moves - a
        refused or failed adoption leaves the retry base
        exactly as it was, and says so in the log and audit.
        The channel needs no counterpart state: consumption
        offsets are persisted by the directive source at poll
        time, before this runs, so neither an in-process retry
        nor a later resume from the new checkpoint can
        re-service the diversion."""
        ph = self.phases[index]
        what = "; ".join(f"{d.get('kind')} {d.get('summary')}"
                         for d in diversions)
        try:
            st = self.ctx.state()
            in_battle = bool(getattr(st, "in_battle", False))
            in_dialog = bool(getattr(st, "in_dialog", False)
                             or False)
        except Exception as exc:
            reason = f"live state unreadable ({exc!r})"
            self.ctx.note(
                f"DIVERSION RE-BASE skipped before phase "
                f"{index + 1} {ph.name}: {reason}; retry base "
                f"unchanged ({self.last_good})")
            self._audit_rebase(index, diversions, None,
                               self.last_good, False, reason)
            return
        if in_battle or in_dialog:
            reason = (f"live state not sane (in_battle="
                      f"{in_battle}, in_dialog={in_dialog})")
            self.ctx.note(
                f"DIVERSION RE-BASE skipped before phase "
                f"{index + 1} {ph.name}: {reason}; retry base "
                f"unchanged ({self.last_good})")
            self._audit_rebase(index, diversions, None,
                               self.last_good, False, reason)
            return
        path = self.diverted_checkpoint_path(index)
        superseded = self.last_good
        try:
            self.ctx.save_state(path)
        except Exception as exc:
            reason = f"checkpoint save failed ({exc!r})"
            self.ctx.note(
                f"DIVERSION RE-BASE skipped before phase "
                f"{index + 1} {ph.name}: {reason}; retry base "
                f"unchanged ({superseded})")
            self._audit_rebase(index, diversions, None,
                               superseded, False, reason)
            return
        self.last_good = path
        self.ctx.note(
            f"DIVERSION RE-BASE before phase {index + 1} "
            f"{ph.name}: {len(diversions)} completed "
            f"diversion(s) [{what}] serviced at this boundary; "
            f"retry base is now {path} (supersedes "
            f"{superseded}); a retry of this phase resumes "
            f"from the post-diversion state")
        self._audit_rebase(index, diversions, path, superseded,
                           True, "")

    def _halt_stopped(self, index: int) -> None:
        """Clean halt on a stop directive: save the live state so
        the run can resume exactly here, and say how."""
        self.stopped_by_directive = True
        stopped = self.out_dir / "stopped.state"
        try:
            self.ctx.save_state(stopped)
            saved = f"state saved to {stopped}"
        except Exception as exc:
            saved = f"state save failed ({exc!r})"
        nxt = self.phases[index].name if index < len(self.phases) else "-"
        self.ctx.note(
            f"RUN HALTED by directive stop before/within phase "
            f"{index + 1}/{len(self.phases)} {nxt}; {saved}; resume "
            f"with --from-phase {nxt} --state {stopped}")

    def run(self) -> bool:
        total = len(self.phases)
        for i in range(self.start_index, total):
            if self._stop_requested():
                self.ctx.note("STOP requested via web control; "
                              f"halting before phase {i + 1}")
                return False
            try:
                diversions_before = self._diversion_len()
                if not self._service_directives():
                    self._halt_stopped(i)
                    return False
                self._maybe_rebase(i, diversions_before)
                done = self._run_one(i)
            except DirectiveStop:
                self._halt_stopped(i)
                return False
            if not done:
                self.ctx.note(
                    f"RUN STOPPED at phase {i + 1}/{total} "
                    f"{self.phases[i].name} after "
                    f"{self.max_retries} retries - see progress log; "
                    f"resume with --resume")
                return False
        self.ctx.note(f"RUN COMPLETE: all {total} phases verified")
        return True

    def _run_one(self, i: int) -> bool:
        ph = self.phases[i]
        total = len(self.phases)
        t0 = time.time()
        if self.provider is not None:
            self.provider.info.update({
                "phase": ph.name, "phase_index": i,
                "phase_total": total, "run_status": "running"})
        for attempt in range(self.max_retries + 1):
            if attempt:
                self.ctx.note(f"PHASE {ph.name}: retry {attempt} "
                              f"from checkpoint {self.last_good}")
                if self.last_good is not None:
                    self.ctx.load_state(self.last_good)
                else:
                    self.ctx.reboot()
            rec = self.recorder
            if rec is not None:
                rec.begin(self.ctx, i, ph.name, attempt)
            res = None
            try:
                res = ph.run(self.ctx)
            except DirectiveStop:
                if rec is not None:
                    rec.abort(self.ctx)
                raise
            except Exception as exc:
                self.ctx.note(f"PHASE {ph.name}: raised {exc!r}")
                res = False
            okv, ev = (res is not False), ""
            if ph.verify is not None:
                try:
                    okv, ev = ph.verify(self.ctx)
                except Exception as exc:
                    okv, ev = False, f"verify raised {exc!r}"
            if rec is not None:
                rec.end(self.ctx, res is not False and okv)
            if res is not False and okv:
                path = self.checkpoint_path(i)
                self.ctx.save_state(path)
                self.last_good = path
                st = self.ctx.state()
                self.ctx.note(
                    f"PHASE {i + 1:02d}/{total} {ph.name} OK "
                    f"wall={time.time() - t0:.1f}s "
                    f"badges={sorted(st.badges)} money={st.money} "
                    f"evidence: {ev} ckpt={path.name}")
                return True
            self.ctx.note(f"PHASE {ph.name} attempt {attempt + 1} "
                          f"FAILED (run={res!r}; verify: {ev})")
        return False


def discover_checkpoints(out_dir) -> list:
    """[(phase_index0, path)] for run/checkpoints/NN-name.state.

    A boundary's post-diversion checkpoint (NN-name-diverted
    .state, docs S47) maps to the same phase index as the
    checkpoint it superseded but sorts AFTER it: it is that
    boundary's later truth, so --resume (which takes the last
    entry) lands on the post-diversion state, matching the
    in-process retry base."""
    ck = Path(out_dir) / "checkpoints"
    found = []
    if ck.is_dir():
        for p in ck.glob("??-*.state"):
            try:
                found.append((int(p.name[:2]) - 1, p))
            except ValueError:
                continue
    return sorted(found, key=lambda t: (
        t[0], t[1].stem.endswith("-diverted"), t[1].name))


# ----------------------------------------------------- web provider

class WebProvider:
    """Feeds web_viewer from the live run; also carries the page's
    start/stop controls back to the runner."""

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.info = {"run_status": "idle", "phase": None,
                     "phase_index": -1, "phase_total": 0}
        self.start_event = threading.Event()
        self.stop_flag = threading.Event()
        self._frame_cache = (0.0, None)
        # The second door into the redirect channel: POST /directive
        # appends here; the runner's channel consumes the same file.
        self.directive_path: Optional[Path] = None

    def frame_png(self):
        now = time.time()
        ts, data = self._frame_cache
        if data is not None and now - ts < 0.25:
            return data
        emu = self.ctx.emu
        if emu is None:
            return None
        try:
            buf = io.BytesIO()
            emu.pb.screen.image.save(buf, format="PNG")
            data = buf.getvalue()
        except Exception:
            return self._frame_cache[1]
        self._frame_cache = (now, data)
        return data

    def state_dict(self):
        from web_viewer import state_to_dict
        info = dict(self.info)
        info["recent_log"] = self.ctx.recent[-12:]
        if self.ctx.emu is None:
            return {**info, "map_id": -1, "map": None, "x": 0, "y": 0,
                    "in_battle": False, "money": 0, "badges": [],
                    "party": []}
        d = state_to_dict(self.ctx.state(), self.ctx.world, info)
        try:
            d["dex"] = rr._dex_owned_count(self.ctx.emu)
        except Exception:
            pass
        return d

    def control(self, action: str) -> dict:
        if action == "start":
            self.start_event.set()
            return {"ok": True, "action": "start"}
        if action == "stop":
            self.stop_flag.set()
            return {"ok": True, "action": "stop"}
        return {"ok": False, "action": action}

    def directive(self, obj) -> dict:
        """Append one directive (the same JSON the file channel
        takes) to the run's directive file."""
        if self.directive_path is None:
            return {"ok": False, "error": "no directive channel"}
        if not isinstance(obj, dict):
            return {"ok": False,
                    "error": "directive must be a JSON object"}
        if "goal" not in obj and "quest" not in obj \
                and "action" not in obj:
            return {"ok": False,
                    "error": "directive needs a 'goal', 'quest' or "
                             "'action' key"}
        from directives import append_directive
        append_directive(self.directive_path, obj)
        return {"ok": True}


# ------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Play the whole of Pokemon Red with the "
                    "deterministic agent (see module docstring).")
    ap.add_argument("--rom", help="path to a Pokemon Red ROM "
                                  "(or set POKERED_ROM)")
    ap.add_argument("--out", default="./run",
                    help="run dir: checkpoints + progress.log "
                         "(default ./run)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the latest checkpoint in --out")
    ap.add_argument("--from-phase", dest="from_phase",
                    help="start at this phase (needs --state or "
                         "checkpoints in --out)")
    ap.add_argument("--state", help="save state file to start from")
    ap.add_argument("--list-phases", action="store_true")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--supervisor", choices=["off", "adapter", "stock"],
                    default="off",
                    help="opening executor planner (default off: "
                         "the deterministic checklist)")
    ap.add_argument("--directives", metavar="FILE",
                    help="live redirect channel: watch FILE (JSON "
                         "Lines) for external directives - validated "
                         "goals that pre-empt the storyline, plus "
                         "pause/resume/stop (see README)")
    ap.add_argument("--web", type=int, metavar="PORT",
                    help="serve the live viewer on this port")
    ap.add_argument("--host", default="127.0.0.1",
                    help="viewer bind address (default localhost; "
                         "0.0.0.0 = LAN, e.g. on an Orin)")
    ap.add_argument("--web-manual", action="store_true",
                    help="with --web: wait for the page's Start "
                         "button before running")
    ap.add_argument("--record", metavar="DIR",
                    help="capture the run to video in DIR: one "
                         "segment per phase attempt, only the "
                         "winning attempt kept (docs S49); "
                         "assemble with assemble_recording.py")
    ap.add_argument("--record-every", type=int, default=64,
                    metavar="N",
                    help="with --record: keep 1-in-N emulator "
                         "frames (default 64, a ~64x time-lapse "
                         "at 60 fps playback)")
    args = ap.parse_args(argv)

    phases = build_phases()
    if args.list_phases:
        for i, ph in enumerate(phases):
            print(f"{i + 1:02d} {ph.name:<16} {ph.title}")
        return 0

    rom = args.rom or os.environ.get("POKERED_ROM")
    if not rom:
        ap.error("no ROM: pass --rom PATH or set POKERED_ROM "
                 "(the ROM is not distributed with this repo)")

    names = [ph.name for ph in phases]
    start_index = 0
    if args.from_phase:
        if args.from_phase not in names:
            ap.error(f"unknown phase {args.from_phase!r}; "
                     f"--list-phases shows all {len(names)}")
        start_index = names.index(args.from_phase)

    ctx = Ctx(rom, args.out, supervisor=args.supervisor)
    recorder = None
    if args.record:
        recorder = PhaseRecorder(args.record,
                                 every=args.record_every)
        ctx.recorder = recorder
        ctx.note(f"RECORD capturing to {args.record} "
                 f"(keep 1-in-{args.record_every} frames @ "
                 f"{recorder.fps} fps; winning attempts only)")
    runner = Runner(ctx, phases, args.out,
                    max_retries=args.max_retries,
                    start_index=start_index, recorder=recorder)

    # The live redirect channel. An explicit --directives FILE wins;
    # with --web alone, the channel defaults to a file inside --out
    # so the viewer page's redirect form works out of the box.
    directives_arg = args.directives
    if directives_arg is None and args.web:
        directives_arg = str(Path(args.out) / "directives.jsonl")
    if directives_arg is not None:
        ctx.enable_directives(directives_arg)

    start_state = args.state
    ckpts = discover_checkpoints(args.out)
    if start_state is None and (args.resume or args.from_phase) and ckpts:
        idx, path = ckpts[-1]
        start_state = str(path)
        if args.resume:
            start_index = idx + 1
            runner.start_index = start_index
    if start_state is not None:
        ctx.load_state(start_state)
        runner.last_good = Path(start_state)
        ctx.note(f"START from state {start_state} at phase "
                 f"{start_index + 1}/{len(phases)} "
                 f"{phases[start_index].name if start_index < len(phases) else '-'}")
    elif start_index == 0:
        ctx.boot_fresh()
        ctx.note("START fresh boot")
    else:
        ap.error("starting mid-game needs --state or existing "
                 "checkpoints in --out (see --resume)")

    if start_index >= len(phases):
        ctx.note("nothing to do: all phases already checkpointed")
        return 0

    provider = None
    server = None
    if args.web:
        from web_viewer import make_server
        provider = WebProvider(ctx)
        runner.provider = provider
        if ctx.directives_path is not None:
            provider.directive_path = ctx.directives_path
            if ctx.channel is not None:
                # The page's Stop also ends a paused run.
                ctx.channel.stop_check = provider.stop_flag.is_set
        server = make_server(args.host, args.web, provider)
        threading.Thread(target=server.serve_forever,
                         daemon=True).start()
        ctx.note(f"WEB viewer on http://{args.host}:{args.web}/ "
                 f"(frame + state; Start/Stop + redirect form)")

    ok = True
    try:
        if provider is not None and args.web_manual:
            provider.info["run_status"] = "waiting for Start"
            ctx.note("WEB manual mode: waiting for Start on the page")
            provider.start_event.wait()
        if provider is not None:
            provider.info["run_status"] = "running"
        ok = runner.run()
        if runner.stopped_by_directive:
            ok = True   # a requested halt is a clean exit
        if provider is not None:
            provider.info["run_status"] = "complete" if ok else "stopped"
    except KeyboardInterrupt:
        ctx.note("interrupted by user")
        ok = False
    if server is not None:
        ctx.note("run finished; viewer still serving - Ctrl-C to exit")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
