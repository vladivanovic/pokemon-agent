"""Tests for the live redirect channel (directives.py), the runner's
directive-stop contract, and the viewer's /directive door.

No ROM: goal validation and one full goal execution run against the
SimEmulator, the same seam the executor tests use. The real-ROM path
is covered by the bounded smoke run, not here."""

import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import directives as dv
import play_full_game as fg
from agent.emu import SimEmulator
from agent.executor import Executor
from agent.memory import EpisodicMemory
from agent.world import default_world
from web_viewer import make_server


class GoalJsonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = default_world()

    def test_by_name(self):
        g = dv.goal_from_json({"target_map_name": "ViridianCity",
                               "reason": "detour"}, self.w)
        self.assertEqual(g.target_map, self.w.map_id("ViridianCity"))
        self.assertEqual(g.kind, "goto")
        self.assertEqual(g.reason, "detour")
        self.assertIsNone(g.target_xy)

    def test_by_id_with_xy(self):
        g = dv.goal_from_json(
            {"target_map": self.w.map_id("PalletTown"),
             "target_xy": [5, 6], "optional": True}, self.w)
        self.assertEqual(g.target_xy, (5, 6))
        self.assertTrue(g.optional)

    def test_unknown_name_rejected(self):
        with self.assertRaises(ValueError):
            dv.goal_from_json({"target_map_name": "NowhereCity"}, self.w)

    def test_unknown_id_rejected(self):
        with self.assertRaises(ValueError):
            dv.goal_from_json({"target_map": 9999}, self.w)

    def test_missing_target_rejected(self):
        with self.assertRaises(ValueError):
            dv.goal_from_json({"reason": "no target"}, self.w)

    def test_non_goto_kind_rejected(self):
        with self.assertRaises(ValueError):
            dv.goal_from_json({"kind": "catch",
                               "target_map_name": "PalletTown"}, self.w)

    def test_not_an_object_rejected(self):
        with self.assertRaises(ValueError):
            dv.goal_from_json("ViridianCity", self.w)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "directives.jsonl"
        self.offset = Path(self.tmp.name) / "directives.offset"

    def test_consumed_exactly_once(self):
        dv.append_directive(self.path, {"action": "pause"})
        src = dv.DirectiveSource(self.path, self.offset)
        items = src.poll()
        self.assertEqual(items, [("directive", {"action": "pause"})])
        self.assertEqual(src.poll(), [])

    def test_resume_does_not_replay(self):
        dv.append_directive(self.path, {"action": "pause"})
        dv.DirectiveSource(self.path, self.offset).poll()
        # a restarted runner (new source, same offset file) sees nothing
        src2 = dv.DirectiveSource(self.path, self.offset)
        self.assertEqual(src2.poll(), [])
        dv.append_directive(self.path, {"action": "resume"})
        self.assertEqual(src2.poll(),
                         [("directive", {"action": "resume"})])

    def test_partial_line_waits_for_newline(self):
        self.path.write_text('{"action": "pa')
        src = dv.DirectiveSource(self.path, self.offset)
        self.assertEqual(src.poll(), [])
        with self.path.open("a") as fh:
            fh.write('use"}\n')
        self.assertEqual(src.poll(),
                         [("directive", {"action": "pause"})])

    def test_malformed_line_consumed_and_reported(self):
        self.path.write_text("not json\n{\"action\": \"stop\"}\n")
        src = dv.DirectiveSource(self.path, self.offset)
        items = src.poll()
        self.assertEqual(items[0][0], "malformed")
        self.assertEqual(items[1], ("directive", {"action": "stop"}))
        self.assertEqual(src.poll(), [])


class FakeHost:
    """Channel host over a SimEmulator standing in Pallet Town."""

    def __init__(self, world):
        self.world = world
        self.memory = EpisodicMemory()
        self.emu = SimEmulator(world, world.map_id("PalletTown"), (5, 6))
        self.notes = []
        self.executed = []

    def note(self, msg):
        self.notes.append(msg)

    def read_state(self):
        return self.emu.read_state()

    def execute_goal(self, goal):
        self.executed.append(goal)
        return True, "fake executor: complete"


class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = default_world()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "directives.jsonl"
        self.host = FakeHost(self.w)
        self.channel = dv.DirectiveChannel(
            self.path, Path(self.tmp.name) / "off", host=self.host,
            audit_path=Path(self.tmp.name) / "audit.jsonl",
            poll_interval=0.02)

    def notes_text(self):
        return "\n".join(self.host.notes)

    def test_no_directives_is_ok_immediately(self):
        self.assertEqual(self.channel.service(), "ok")

    def test_valid_goal_executes(self):
        dv.append_directive(self.path,
                            {"goal": {"target_map_name": "ViridianCity"}})
        self.assertEqual(self.channel.service(), "ok")
        self.assertEqual(len(self.host.executed), 1)
        self.assertEqual(self.host.executed[0].target_map,
                         self.w.map_id("ViridianCity"))
        self.assertIn("ACCEPTED", self.notes_text())
        self.assertIn("OUTCOME", self.notes_text())

    def test_unreachable_goal_rejected_with_reason(self):
        dv.append_directive(self.path,
                            {"goal": {"target_map_name": "CinnabarIsland"}})
        self.assertEqual(self.channel.service(), "ok")
        self.assertEqual(self.host.executed, [])
        self.assertIn("REJECTED", self.notes_text())
        self.assertIn("surf", self.notes_text())

    def test_unparseable_goal_rejected(self):
        dv.append_directive(self.path,
                            {"goal": {"target_map_name": "NowhereCity"}})
        self.assertEqual(self.channel.service(), "ok")
        self.assertEqual(self.host.executed, [])
        self.assertIn("REJECTED", self.notes_text())

    def test_malformed_line_logged_run_undisturbed(self):
        self.path.write_text("{oops\n")
        self.assertEqual(self.channel.service(), "ok")
        self.assertIn("MALFORMED", self.notes_text())
        self.assertEqual(self.host.executed, [])

    def test_unknown_action_rejected(self):
        dv.append_directive(self.path, {"action": "explode"})
        self.assertEqual(self.channel.service(), "ok")
        self.assertIn("REJECTED", self.notes_text())

    def test_stop_directive(self):
        dv.append_directive(self.path, {"action": "stop"})
        self.assertEqual(self.channel.service(), "stop")

    def test_audit_trail_written(self):
        dv.append_directive(self.path, {"action": "pause"})
        dv.append_directive(self.path, {"action": "resume"})
        self.assertEqual(self.channel.service(), "ok")
        records = [json.loads(l) for l in
                   (Path(self.tmp.name) / "audit.jsonl")
                   .read_text().splitlines()]
        self.assertEqual([r["result"] for r in records],
                         ["action:pause", "action:resume"])
        self.assertTrue(all(r["source"] == "external" for r in records))

    def test_audit_records_are_not_reconsumed(self):
        # Regression (smoke): audit writes must never land in the
        # channel file - the channel would eat its own audit trail.
        dv.append_directive(self.path, {"action": "pause"})
        dv.append_directive(self.path, {"action": "resume"})
        self.assertEqual(self.channel.service(), "ok")
        self.assertEqual(self.channel.service(), "ok")
        self.assertNotIn("MALFORMED", self.notes_text())

    def test_audit_path_must_differ_from_channel_file(self):
        with self.assertRaises(ValueError):
            dv.DirectiveChannel(self.path, None, host=self.host,
                                audit_path=self.path)

    def test_pause_blocks_goal_queues_then_resume_runs_it(self):
        dv.append_directive(self.path, {"action": "pause"})
        dv.append_directive(self.path,
                            {"goal": {"target_map_name": "ViridianCity"}})
        result = []
        t = threading.Thread(
            target=lambda: result.append(self.channel.service()))
        t.start()
        # give the channel time to consume pause + queue the goal
        deadline = time.time() + 5
        while "queued" not in self.notes_text() and time.time() < deadline:
            time.sleep(0.02)
        self.assertIn("queued", self.notes_text())
        self.assertEqual(self.host.executed, [])
        self.assertTrue(t.is_alive())  # still holding the pause
        dv.append_directive(self.path, {"action": "resume"})
        t.join(timeout=5)
        self.assertFalse(t.is_alive())
        self.assertEqual(result, ["ok"])
        self.assertEqual(len(self.host.executed), 1)

    def test_pause_then_stop_skips_queued_goal(self):
        dv.append_directive(self.path, {"action": "pause"})
        dv.append_directive(self.path,
                            {"goal": {"target_map_name": "ViridianCity"}})
        result = []
        t = threading.Thread(
            target=lambda: result.append(self.channel.service()))
        t.start()
        deadline = time.time() + 5
        while "queued" not in self.notes_text() and time.time() < deadline:
            time.sleep(0.02)
        dv.append_directive(self.path, {"action": "stop"})
        t.join(timeout=5)
        self.assertEqual(result, ["stop"])
        self.assertEqual(self.host.executed, [])

    def test_executor_exception_is_an_outcome_not_a_crash(self):
        def boom(goal):
            raise RuntimeError("kaput")

        self.host.execute_goal = boom
        dv.append_directive(self.path,
                            {"goal": {"target_map_name": "ViridianCity"}})
        self.assertEqual(self.channel.service(), "ok")
        self.assertIn("OUTCOME", self.notes_text())
        self.assertIn("failed", self.notes_text())
        self.assertIn("kaput", self.notes_text())

    def test_consumed_once_across_channel_instances(self):
        dv.append_directive(self.path,
                            {"goal": {"target_map_name": "ViridianCity"}})
        self.assertEqual(self.channel.service(), "ok")
        host2 = FakeHost(self.w)
        ch2 = dv.DirectiveChannel(
            self.path, Path(self.tmp.name) / "off", host=host2,
            poll_interval=0.02)
        self.assertEqual(ch2.service(), "ok")
        self.assertEqual(host2.executed, [])


class ScriptedState:
    """Minimal GameState stand-in: what validate_goal and
    Ctx.execute_goal read (map, tile, badges, capabilities)."""

    def __init__(self, world, map_name, xy=(5, 6), caps=()):
        self.map_id = world.map_id(map_name)
        self.x, self.y = xy
        self.badges = set()
        self._caps = set(caps)
        self.in_battle = False
        self.in_dialog = False

    def capabilities(self):
        return set(self._caps)


class ScriptedEmu:
    def __init__(self, state):
        self._state = state
        self.waits = 0

    def read_state(self):
        return self._state

    def set_state(self, state):
        self._state = state

    def wait_free(self):
        self.waits += 1


class ScriptedExecutor:
    """ex.run(max_goals=1) outcomes scripted per call. Each entry
    is (status, goals_done, log_entry, effect); effect(emu) runs
    just before the result returns - it moves the player, drops a
    capability, or does nothing (a stalled attempt)."""

    def __init__(self, emu, script):
        self.planner = None
        self.emu = emu
        self.script = list(script)
        self.calls = 0

    def run(self, max_goals=1):
        self.calls += 1
        status, done, entry, effect = self.script.pop(0)
        if effect is not None:
            effect(self.emu)
        return SimpleNamespace(status=status, goals_done=done,
                               log=[entry] if entry else [])


def _stuck(error="battle interrupted walk"):
    return ("stuck", 0, {"error": error}, None)


class ExecuteGoalRetryTests(unittest.TestCase):
    """Ctx.execute_goal's bounded re-proposal loop (docs S45): the
    fix for probe183's 0/4 diversions. Scripted executor, real
    validator, real world - the loop's bounding decisions are
    what's pinned here; the live journeys are probe184's job."""

    @classmethod
    def setUpClass(cls):
        cls.w = default_world()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _ctx(self, emu, ex):
        ctx = fg.Ctx("unused.gbc", self.tmp.name)
        ctx.emu = emu
        ctx.ex = ex
        ctx.memory = EpisodicMemory()
        ctx.audit_path = Path(self.tmp.name) / "directives-audit.jsonl"
        return ctx

    def _audit(self, ctx):
        if not ctx.audit_path.exists():
            return []
        return [json.loads(l) for l in
                ctx.audit_path.read_text().splitlines()]

    def _goal(self, name):
        from agent.goals import Goal
        return Goal("goto", self.w.map_id(name))

    def test_success_on_a_later_attempt(self):
        w = self.w
        emu = ScriptedEmu(ScriptedState(w, "PalletTown", (5, 6)))
        route1 = ScriptedState(w, "Route1", (10, 20))
        route1b = ScriptedState(w, "Route1", (10, 30))
        viridian = ScriptedState(w, "ViridianCity", (4, 4))
        ex = ScriptedExecutor(emu, [
            ("stuck", 0, {"error": "battle interrupted walk"},
             lambda e: e.set_state(route1)),
            ("stuck", 0, {"error": "dialog interrupted walk"},
             lambda e: e.set_state(route1b)),
            ("complete", 1, {}, lambda e: e.set_state(viridian)),
        ])
        ctx = self._ctx(emu, ex)
        goal = self._goal("ViridianCity")
        ok, detail = ctx.execute_goal(goal)
        self.assertTrue(ok, detail)
        self.assertEqual(ex.calls, 3)
        self.assertIn("complete after 3 attempt(s)", detail)
        self.assertEqual(
            [r["result"] for r in self._audit(ctx)],
            ["stuck", "stuck", "complete"])
        self.assertEqual(
            [r["attempt"] for r in self._audit(ctx)], [1, 2, 3])
        # storyline parity: the goal was forgiven after each
        # stuck attempt, so the validator's budget resets.
        forgives = [e for e in ctx.memory.events
                    if e["kind"] == "forgive"
                    and e["goal"] == goal.key()]
        self.assertEqual(len(forgives), 2)

    def test_no_progress_goal_fails_bounded(self):
        w = self.w
        emu = ScriptedEmu(ScriptedState(w, "PalletTown", (5, 6)))
        ex = ScriptedExecutor(emu, [_stuck() for _ in range(10)])
        ctx = self._ctx(emu, ex)
        ok, detail = ctx.execute_goal(self._goal("ViridianCity"))
        self.assertFalse(ok)
        # 3 consecutive attempts ending on their start tile: the
        # no-progress brake fires long before the attempt cap.
        self.assertEqual(ex.calls, fg.GOAL_NO_PROGRESS_LIMIT)
        self.assertIn("no progress in 3 consecutive attempts",
                      detail)
        self.assertEqual(len(self._audit(ctx)), ex.calls)

    def test_attempt_cap_respected(self):
        w = self.w
        emu = ScriptedEmu(ScriptedState(w, "Route1", (10, 20)))
        spots = [ScriptedState(w, "Route1", (10, 22)),
                 ScriptedState(w, "Route1", (10, 20))]
        script = []
        for i in range(10):
            target = spots[i % 2]
            script.append(("stuck", 0,
                           {"error": "battle interrupted walk"},
                           lambda e, t=target: e.set_state(t)))
        ex = ScriptedExecutor(emu, script)
        ctx = self._ctx(emu, ex)
        ok, detail = ctx.execute_goal(self._goal("ViridianCity"),
                                      max_attempts=5)
        self.assertFalse(ok)
        self.assertEqual(ex.calls, 5)
        self.assertIn("attempt budget exhausted (5)", detail)

    def test_mid_retry_validator_refusal_stops_at_once(self):
        w = self.w
        state = ScriptedState(w, "PalletTown", (5, 6), caps={"surf"})
        emu = ScriptedEmu(state)

        def drop_surf(e):
            e.read_state()._caps = set()

        ex = ScriptedExecutor(emu, [
            ("stuck", 0, {"error": "battle interrupted walk"},
             drop_surf),
            _stuck(),
        ])
        ctx = self._ctx(emu, ex)
        ok, detail = ctx.execute_goal(self._goal("CinnabarIsland"))
        self.assertFalse(ok)
        # attempt 2 never ran: re-validation refused it first.
        self.assertEqual(ex.calls, 1)
        self.assertIn("validator refused before attempt 2", detail)
        self.assertIn("surf", detail)
        self.assertEqual(self._audit(ctx)[-1]["result"], "refused")

    def test_blocked_is_terminal_not_retried(self):
        w = self.w
        emu = ScriptedEmu(ScriptedState(w, "PalletTown", (5, 6)))
        ex = ScriptedExecutor(emu, [
            ("blocked", 0,
             {"problems": ["no route to ViridianCity at all"]}, None),
            ("complete", 1, {}, None),
        ])
        ctx = self._ctx(emu, ex)
        ok, detail = ctx.execute_goal(self._goal("ViridianCity"))
        self.assertFalse(ok)
        self.assertEqual(ex.calls, 1)
        self.assertTrue(detail.startswith("executor: blocked"))

    def test_already_satisfied_needs_no_executor_run(self):
        w = self.w
        emu = ScriptedEmu(ScriptedState(w, "ViridianCity", (4, 4)))
        ex = ScriptedExecutor(emu, [])
        ctx = self._ctx(emu, ex)
        ok, detail = ctx.execute_goal(self._goal("ViridianCity"))
        self.assertTrue(ok, detail)
        self.assertEqual(ex.calls, 0)
        self.assertIn("already satisfied", detail)
        records = self._audit(ctx)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["result"], "satisfied")
        self.assertEqual(records[0]["attempt"], 0)

    def test_stop_pending_aborts_between_attempts(self):
        w = self.w
        emu = ScriptedEmu(ScriptedState(w, "PalletTown", (5, 6)))
        route1 = ScriptedState(w, "Route1", (10, 20))
        ex = ScriptedExecutor(emu, [
            ("stuck", 0, {"error": "battle interrupted walk"},
             lambda e: e.set_state(route1)),
            ("complete", 1, {}, None),
        ])
        ctx = self._ctx(emu, ex)
        ctx.channel = SimpleNamespace(
            pending_controls=lambda: (True, False))
        ok, detail = ctx.execute_goal(self._goal("ViridianCity"))
        self.assertFalse(ok)
        self.assertEqual(ex.calls, 1)
        self.assertIn("stop directive is pending", detail)


class DiversionRecordTests(unittest.TestCase):
    """Ctx records COMPLETED diversions only (docs S47): a
    goal's success and a quest's "executed" land in
    ctx.diversions; refusals and failures never do - their
    state is not a timeline a retry may be based on."""

    @classmethod
    def setUpClass(cls):
        cls.w = default_world()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _ctx(self, emu, ex):
        ctx = fg.Ctx("unused.gbc", self.tmp.name)
        ctx.emu = emu
        ctx.ex = ex
        ctx.memory = EpisodicMemory()
        return ctx

    def test_goal_success_records_a_diversion(self):
        w = self.w
        emu = ScriptedEmu(ScriptedState(w, "ViridianCity", (4, 4)))
        ctx = self._ctx(emu, ScriptedExecutor(emu, []))
        from agent.goals import Goal
        ok, _ = ctx.execute_goal(Goal("goto", w.map_id("ViridianCity")))
        self.assertTrue(ok)
        self.assertEqual(len(ctx.diversions), 1)
        self.assertEqual(ctx.diversions[0]["kind"], "goal")

    def test_goal_failure_records_nothing(self):
        w = self.w
        emu = ScriptedEmu(ScriptedState(w, "PalletTown", (5, 6)))
        ex = ScriptedExecutor(emu, [_stuck() for _ in range(10)])
        ctx = self._ctx(emu, ex)
        from agent.goals import Goal
        ok, _ = ctx.execute_goal(Goal("goto", w.map_id("ViridianCity")))
        self.assertFalse(ok)
        self.assertEqual(ctx.diversions, [])

    def test_quest_outcomes_record_only_executed(self):
        import quests as quest_lib
        ctx = self._ctx(None, None)
        seen = []
        original = quest_lib.run_quest
        try:
            for outcome, want in (("ok", "executed"),
                                  ("refused", "rejected"),
                                  ("failed", "failed")):
                quest_lib.run_quest = lambda *a, _o=outcome, **k: \
                    SimpleNamespace(outcome=_o, detail=f"d-{_o}")
                got, _ = ctx.execute_quest("heal", {})
                seen.append(got)
                self.assertEqual(got, want)
        finally:
            quest_lib.run_quest = original
        self.assertEqual(seen, ["executed", "rejected", "failed"])
        self.assertEqual(len(ctx.diversions), 1)
        self.assertEqual(ctx.diversions[0]["kind"], "quest")
        self.assertEqual(ctx.diversions[0]["summary"], "heal")


class RebaseChannelIntegrationTests(unittest.TestCase):
    """Runner + real DirectiveChannel (docs S47): a goal
    serviced at a boundary re-bases the next phase's retry,
    and neither the in-process retry nor a fresh channel over
    the same files (a resume from the re-based checkpoint)
    ever re-services it - the persisted offset is the only
    channel state the re-based timeline needs."""

    @classmethod
    def setUpClass(cls):
        cls.w = default_world()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.chan_path = self.out / "directives.jsonl"
        self.offset_path = self.out / "directives.offset"

    def _host(self, diversions, executed):
        host = FakeHost(self.w)

        def execute_goal(goal):
            executed.append(goal)
            diversions.append({"kind": "goal",
                               "summary": goal.key(),
                               "detail": "fake complete"})
            return True, "fake complete"

        host.execute_goal = execute_goal
        return host

    def test_rebased_retry_never_re_services(self):
        diversions, executed = [], []
        host = self._host(diversions, executed)
        channel = dv.DirectiveChannel(
            self.chan_path, self.offset_path, host=host,
            audit_path=self.out / "audit.jsonl", poll_interval=0.02)

        class Ctx:
            def __init__(self):
                self.notes = []
                self.loads = []
                self.rebases = []
                self.diversions = diversions

            def note(self, msg):
                self.notes.append(msg)

            def state(self):
                return SimpleNamespace(badges=set(), money=0,
                                       in_battle=False,
                                       in_dialog=False)

            def save_state(self, path):
                Path(path).write_bytes(b"s")

            def load_state(self, path):
                self.loads.append(str(path))

            def reboot(self):
                pass

            def service_directives(self):
                return channel.service()

            def audit_diversion_rebase(self, **kw):
                self.rebases.append(kw)

        ctx = Ctx()

        def phase_one(c):
            # an external writer lands the goal mid-phase; it
            # is serviced at the NEXT boundary
            dv.append_directive(
                self.chan_path,
                {"goal": {"target_map_name": "ViridianCity"}})
            return True

        calls = {"n": 0}

        def phase_two(c):
            calls["n"] += 1
            return calls["n"] >= 2  # fail once, then pass

        phases = [fg.Phase("one", "one", phase_one,
                           lambda c: (True, "")),
                  fg.Phase("two", "two", phase_two,
                           lambda c: (True, ""))]
        r = fg.Runner(ctx, phases, self.out, max_retries=2)
        self.assertTrue(r.run())
        self.assertEqual(len(executed), 1)
        self.assertEqual(len(ctx.rebases), 1)
        self.assertTrue(ctx.rebases[0]["adopted"])
        # the retry loaded the post-diversion checkpoint
        self.assertEqual(len(ctx.loads), 1)
        self.assertTrue(ctx.loads[0].endswith(
            "01-one-diverted.state"))
        # a further service in this process: nothing replays
        self.assertEqual(channel.service(), "ok")
        self.assertEqual(len(executed), 1)
        # a fresh channel over the same files (the resume
        # case): the persisted offset still covers the goal
        executed2 = []
        host2 = self._host([], executed2)
        channel2 = dv.DirectiveChannel(
            self.chan_path, self.offset_path, host=host2,
            poll_interval=0.02)
        self.assertEqual(channel2.service(), "ok")
        self.assertEqual(executed2, [])


class SimExecutionTests(unittest.TestCase):
    """The full path on the sim seam: parse -> validate -> the
    executor's own loop walks the goal (Pallet -> Viridian)."""

    def test_external_goal_walks_to_viridian(self):
        w = default_world()
        emu = SimEmulator(w, w.map_id("PalletTown"), (5, 6))
        memory = EpisodicMemory()
        goal = dv.goal_from_json({"target_map_name": "ViridianCity"}, w)
        ex = Executor(emu, w, fg._OneShotPlanner(goal), memory)
        result = ex.run(max_goals=1)
        self.assertEqual(result.goals_done, 1, result.log)
        self.assertEqual(emu.read_state().map_id,
                         w.map_id("ViridianCity"))


class RunnerDirectiveTests(unittest.TestCase):
    """The runner's side of the contract, with a duck-typed ctx."""

    class Ctx:
        def __init__(self, service_result="ok", raise_stop=False):
            self.notes = []
            self.saved = []
            self._service_result = service_result
            self._raise_stop = raise_stop

        def note(self, msg):
            self.notes.append(msg)

        def state(self):
            return SimpleNamespace(badges=set(), money=0)

        def save_state(self, path):
            Path(path).write_bytes(b"s")
            self.saved.append(str(path))

        def load_state(self, path):
            pass

        def reboot(self):
            pass

        def service_directives(self):
            if self._raise_stop:
                return "stop"
            return self._service_result

    def _runner(self, ctx, phases):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return fg.Runner(ctx, phases, tmp.name), Path(tmp.name)

    def test_stop_at_boundary_halts_cleanly(self):
        ctx = self.Ctx(service_result="stop")
        phases = [fg.Phase("a", "a", lambda c: True, lambda c: (True, ""))]
        r, out = self._runner(ctx, phases)
        self.assertFalse(r.run())
        self.assertTrue(r.stopped_by_directive)
        self.assertTrue((out / "stopped.state").exists())

    def test_directive_stop_mid_phase_halts_cleanly(self):
        def boom(ctx):
            raise fg.DirectiveStop("stop directive")

        ctx = self.Ctx()
        phases = [fg.Phase("a", "a", boom, lambda c: (True, "")),
                  fg.Phase("b", "b", lambda c: True, lambda c: (True, ""))]
        r, out = self._runner(ctx, phases)
        self.assertFalse(r.run())
        self.assertTrue(r.stopped_by_directive)
        self.assertTrue((out / "stopped.state").exists())
        self.assertIn("HALTED by directive stop", "\n".join(ctx.notes))


class CtxHostProtocolTests(unittest.TestCase):
    """Regression (smoke): the channel's host protocol and Ctx's
    method names drifted apart once - FakeHost defined execute_goal
    while Ctx grew execute_external_goal, and only the real emulator
    noticed. Pin the contract on the real class."""

    def test_ctx_satisfies_the_channel_host_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = fg.Ctx("unused.gbc", tmp)
            for attr in ("world", "memory", "note", "read_state",
                         "execute_goal", "service_directives"):
                self.assertTrue(hasattr(ctx, attr), attr)
            self.assertTrue(callable(ctx.execute_goal))
            self.assertTrue(callable(ctx.read_state))


class PeekTests(unittest.TestCase):
    """peek_pending / pending_controls: the mid-phase frame hook's
    non-consuming view of the channel (docs S44). service() must
    remain the only consumer."""

    @classmethod
    def setUpClass(cls):
        cls.w = default_world()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "directives.jsonl"
        self.host = FakeHost(self.w)
        self.channel = dv.DirectiveChannel(
            self.path, Path(self.tmp.name) / "off", host=self.host,
            audit_path=Path(self.tmp.name) / "audit.jsonl",
            poll_interval=0.02)

    def test_peek_does_not_consume(self):
        dv.append_directive(self.path, {"action": "pause"})
        dv.append_directive(self.path, {"action": "resume"})
        want = [{"action": "pause"}, {"action": "resume"}]
        self.assertEqual(self.channel.peek_pending(), want)
        self.assertEqual(self.channel.peek_pending(), want)
        self.assertEqual(self.channel.source.offset, 0)
        # service() still sees (and handles) both, in order.
        self.assertEqual(self.channel.service(), "ok")
        self.assertEqual(self.channel.peek_pending(), [])

    def test_peek_waits_for_complete_lines(self):
        self.path.write_text('{"action": "pa')
        self.assertEqual(self.channel.peek_pending(), [])
        with self.path.open("a") as fh:
            fh.write('use"}\n')
        self.assertEqual(self.channel.peek_pending(),
                         [{"action": "pause"}])

    def test_pending_controls_fold_in_file_order(self):
        self.assertEqual(self.channel.pending_controls(),
                         (False, False))
        dv.append_directive(self.path, {"action": "pause"})
        self.assertEqual(self.channel.pending_controls(),
                         (False, True))
        dv.append_directive(self.path,
                            {"goal": {"target_map_name": "PalletTown"}})
        self.assertEqual(self.channel.pending_controls(),
                         (False, True))
        dv.append_directive(self.path, {"action": "resume"})
        self.assertEqual(self.channel.pending_controls(),
                         (False, False))
        dv.append_directive(self.path, {"action": "stop"})
        self.assertEqual(self.channel.pending_controls(),
                         (True, False))
        # ...and none of that consumed anything.
        self.assertEqual(self.channel.source.offset, 0)


class FrameHookTests(unittest.TestCase):
    """Ctx._directive_frame_hook: stop/pause enforcement between
    service points (docs S44), driven by a stub channel."""

    class StubChannel:
        def __init__(self, controls=((False, False),),
                     stop_check=None):
            self.executing = False
            self.stop_requested = False
            self.stop_check = stop_check
            self._controls = list(controls)

        def pending_controls(self):
            if len(self._controls) > 1:
                return self._controls.pop(0)
            return self._controls[0]

    def _ctx(self, channel):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = fg.Ctx("unused.gbc", tmp.name)
        ctx.channel = channel
        ctx._hook_last = 0.0
        return ctx

    def test_no_channel_is_a_noop(self):
        ctx = self._ctx(None)
        self.assertIsNone(ctx._directive_frame_hook())

    def test_pending_stop_raises(self):
        ctx = self._ctx(self.StubChannel(controls=[(True, False)]))
        with self.assertRaises(fg.DirectiveStop):
            ctx._directive_frame_hook()

    def test_web_stop_flag_raises(self):
        ctx = self._ctx(self.StubChannel(stop_check=lambda: True))
        with self.assertRaises(fg.DirectiveStop):
            ctx._directive_frame_hook()

    def test_stands_down_while_channel_executes(self):
        ch = self.StubChannel(controls=[(True, False)])
        ch.executing = True
        ctx = self._ctx(ch)
        self.assertIsNone(ctx._directive_frame_hook())

    def test_pause_blocks_until_resume(self):
        ch = self.StubChannel(
            controls=[(False, True), (False, True), (False, False)])
        ctx = self._ctx(ch)
        t0 = time.time()
        self.assertIsNone(ctx._directive_frame_hook())
        self.assertGreaterEqual(time.time() - t0, 0.35)
        notes = "\n".join(ctx.recent)
        self.assertIn("holding mid-phase", notes)
        self.assertIn("continuing mid-phase", notes)

    def test_stop_while_paused_raises(self):
        ch = self.StubChannel(
            controls=[(False, True), (True, True)])
        ctx = self._ctx(ch)
        with self.assertRaises(fg.DirectiveStop):
            ctx._directive_frame_hook()


class WebDoorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "directives.jsonl"
        ctx = SimpleNamespace(recent=[], emu=None, world=None)
        self.provider = fg.WebProvider(ctx)
        self.provider.directive_path = self.path

    def test_provider_directive_appends(self):
        self.assertEqual(
            self.provider.directive({"action": "pause"}), {"ok": True})
        lines = self.path.read_text().splitlines()
        self.assertEqual(json.loads(lines[0]), {"action": "pause"})

    def test_provider_directive_validates_shape(self):
        self.assertFalse(self.provider.directive("pause")["ok"])
        self.assertFalse(self.provider.directive({})["ok"])
        self.assertFalse(Path(self.path).exists())

    def test_provider_directive_accepts_quest(self):
        # Regression (probe183): the web door refused quest
        # directives outright - only 'goal'/'action' keys passed.
        self.assertEqual(
            self.provider.directive({"quest": "heal", "args": {}}),
            {"ok": True})
        lines = self.path.read_text().splitlines()
        self.assertEqual(json.loads(lines[0]),
                         {"quest": "heal", "args": {}})

    def test_http_endpoint_appends_to_same_file(self):
        server = make_server("127.0.0.1", 0, self.provider)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port,
                                              timeout=5)
            conn.request("POST", "/directive",
                         body=json.dumps(
                             {"goal": {"target_map_name": "PalletTown"}}),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertTrue(json.loads(resp.read())["ok"])
            conn.request("POST", "/directive", body="{not json",
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertFalse(json.loads(resp.read())["ok"])
            conn.close()
        finally:
            server.shutdown()
        lines = self.path.read_text().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0]),
                         {"goal": {"target_map_name": "PalletTown"}})

    def test_page_has_redirect_form(self):
        from web_viewer import PAGE
        self.assertIn("/directive", PAGE)
        self.assertIn("btnGoal", PAGE)


if __name__ == "__main__":
    unittest.main()
