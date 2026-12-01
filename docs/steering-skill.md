# Steering a live Pokémon Red run — an agent skill

**Who this document is for:** an agent (an LLM supervisor, a script,
another program) that has never seen this repository and wants to
*steer* a live full-game run of Pokémon Red: watch it play, send it
somewhere else, make it heal or catch something, pause it, stop it.
Everything you need is in this file. Every shape below is copied
from the code (`web_viewer.py`, `directives.py`,
`play_full_game.py`, `quests.py`, `agent/goals.py`) — if this file
and the code ever disagree, the code wins and this file has a bug.

## The model in one paragraph

The runner (`play_full_game.py`) plays the whole game by itself:
34 phases, deterministic, RAM-verified, checkpointed after every
phase. You do **not** drive it frame by frame and you cannot send
button presses. You *propose* interventions over a small typed
channel — a **goal** ("go to this map"), a **quest** ("heal the
party", "catch this species"), or a **control action**
(pause / resume / stop). Every proposal is judged against the live
RAM state before anything moves: goals pass through
`validate_goal`, quests check their own declared preconditions.
Accepted proposals execute through the game's own proven machinery,
then the storyline resumes and absorbs wherever you left the
player. Rejected proposals change nothing and tell you why. **You
propose; the validator disposes.** That asymmetry is the whole
design — it is what makes the channel safe to hand to any agent.

## 1. Launch a steerable run

Run from the repository root. Prerequisites:

- **PyBoy importable** — the repo's one runtime dependency (the
  runs this file describes were verified on PyBoy 2.9.0). The
  runner sets headless SDL drivers itself.
- **The ROM** is not distributed with the repo; supply it via
  `--rom` or the `POKERED_ROM` environment variable. Everything
  here was verified against retail Pokémon Red (md5
  `3d45c1ee9abd5738df46d2bdda8b57dc`).
- **No stale battery save beside the ROM — fresh boots only.**
  PyBoy loads `<rom>.ram`, the file sitting next to the ROM, as
  the cartridge's battery SRAM. If a leftover save sits there, a
  *fresh* boot's flow changes and phase 1 fails deterministically
  with `player naming did not confirm (expected Oak's 'So your
  name is...' line)`. For a fresh run, point `--rom` at a ROM
  copy with **no `.ram` sibling** (e.g. copy the ROM into your
  scratch directory first). Runs started from `--state` /
  `--resume` load save states and are not affected by this.

```bash
export POKERED_ROM=/path/to/pokered.gbc

python3 play_full_game.py \
    --out run \
    --web 8000 \
    --web-manual \
    --directives run/directives.jsonl
```

What the flags do:

| Flag | Meaning |
|---|---|
| `--out DIR` | Run directory (default `./run`). Everything the run writes lives here — see the layout below. Use a fresh directory per run lineage. |
| `--web PORT` | Serve the live viewer + control/directive endpoints on `http://127.0.0.1:PORT`. Binds **localhost by default** (`--host` changes it — see §7 before you ever do). |
| `--web-manual` | With `--web`: do not start playing until a Start arrives (`POST /control {"action": "start"}` or the page's button). Without it, a `--web` run starts playing immediately at launch. |
| `--directives FILE` | The live redirect channel: an append-only JSON Lines file the runner watches. With `--web` and no explicit `--directives`, the channel defaults to `<out>/directives.jsonl`. |
| `--resume` | Continue from the latest checkpoint in `--out`. |
| `--from-phase NAME --state FILE` | Start at a named phase from a save state (e.g. resuming a stopped run). `--list-phases` prints the 34 phase names. |
| `--max-retries N` | Per-phase retry budget from the phase-start checkpoint (default 2), then the runner stops and reports. It never skips a phase. |
| `--supervisor off\|adapter\|stock` | The *built-in* proposer for the opening stretch (default `off`). Independent of you: the channel works the same either way. |

Run directory layout (`<out>/`):

| Path | What it is |
|---|---|
| `checkpoints/NN-<phase>.state` | Save state written after each completed phase (`01-intro.state`, …). The phase retry base. A completed boundary diversion adds a `<stem>-diverted.state` beside it, which then becomes the retry base (§5, durability). |
| `progress.log` | Timestamped run log. Every directive verdict appears here, prefixed `DIRECTIVE`. **This is your primary observation feed** (see §2). |
| `directives-audit.jsonl` | One JSON record per directive, plus one per goal-execution attempt. The verdict of record (§4). |
| `directives.offset` | Byte offset of consumed channel input. Exactly-once bookkeeping — never edit it. |
| `supervisor_log.jsonl` | Goal proposals and outcomes; yours are tagged `planner: "external"`. |
| `stopped.state` | Saved on a clean stop; resume with `--from-phase <next> --state <out>/stopped.state`. |
| `quest-checkpoints/` | Pre-engagement checkpoints written by quests that take risks (e.g. `catch_static`). |

Files are created **lazily**: at launch only `progress.log` and
`checkpoints/` exist. `directives.offset` appears once the
channel first persists consumption, `directives-audit.jsonl` with
the first directive the channel handles, `supervisor_log.jsonl`
with the first recorded proposal, `stopped.state` only on a
directive stop. **An absent audit file before your first
directive is normal, not a fault** — there is simply no verdict
to read yet.

What healthy looks like, so you can tell it from broken: a fresh
boot writes `checkpoints/01-intro.state` within seconds
(`PHASE 01/34 intro OK wall≈4s` in the log), and phase lines keep
coming. If instead you see `PHASE intro … FAILED` and
`RUN STOPPED at phase 1/34` within ~10 s, the run is already over
— see §8.

Two lifecycle facts that surprise everyone once:

- **After the run halts or completes, a `--web` process keeps
  serving** ("run finished; viewer still serving — Ctrl-C to
  exit"). Terminating the runner process is *your* job.
- A requested stop is a clean exit, not a failure: the runner
  saves `stopped.state`, logs how to resume, and reports success.

## 2. Observe — and the one hazard that can wedge your run

HTTP observation endpoints:

| Endpoint | Returns |
|---|---|
| `GET /` | The human viewer page (screen, status, redirect form). For humans; don't scrape it. |
| `GET /frame.png` | The current game frame as a 160×144 PNG (503 until the first frame exists). Cached ~250 ms by the provider. |
| `GET /state.json` | Live state JSON — see below. **Read the hazard warning before using it.** |

`/state.json` fields: `map_id`, `map` (world-model name, e.g.
`"PewterCity"`), `x`, `y`, `in_battle`, `money`, `badges` (array of
badge names), `party` (array of `{species_id, level, hp, max_hp}`),
`dex` (owned count), plus runner bookkeeping: `phase`,
`phase_index`, `phase_total`, `run_status`, and `recent_log` (the
last ~12 progress lines).

> **⚠ HAZARD — `/state.json` is NOT a passive read.** Serving it
> calls the emulator's state reader from the HTTP thread,
> unsynchronised with the game thread. Whenever a warp has just
> fired, that reader *ticks the emulator* — up to ~320 frames —
> waiting for the position to settle. One read is harmless. An
> agent polling at ~1 Hz injects those ticks constantly and can
> wedge the very run it is steering (measured in probe184, docs
> §45: 4 of 5 polling-driven boots wedged). **Rules: poll
> `/state.json` no faster than once every 5 seconds, and prefer
> file-watching `progress.log` and `directives-audit.jsonl`,
> which are truly passive.** The bundled web page polls at 1 Hz
> for human watching; that is not a pattern to copy.

`progress.log` is the feed to live on: phase completions with
RAM-verified evidence (`PHASE 03/34 boulder OK wall=89.7s
badges=['BOULDER'] money=…`), every directive's acceptance,
rejection (with the reason) and outcome, and halt/resume lines.
One diagnostic note: if a run fails *identically with zero
`/state.json` reads*, polling was not the cause — the hazard
needs polling to bite. Look at the failure itself (§8).

## 3. Intervene

### 3.1 Two doors, one channel

A directive is one JSON object. You can deliver it two ways —
they land in the same file and are consumed identically:

```bash
# Door 1: append a line to the channel file (whole line, newline-terminated)
echo '{"quest": "heal", "args": {}}' >> run/directives.jsonl

# Door 2: POST the same object to the viewer
curl -s -X POST localhost:8000/directive \
  -H 'Content-Type: application/json' \
  -d '{"quest": "heal", "args": {}}'
```

`POST /directive` replies `{"ok": true}` when the object was
*queued* — it only checks that the body is a JSON object carrying
a `goal`, `quest` or `action` key (otherwise
`{"ok": false, "error": …}`). **Queued is not accepted.** The
verdict — accepted, rejected, executed, failed — arrives later, in
`progress.log` and `directives-audit.jsonl` (§4), when the channel
services the directive (§3.5). Writers must append **whole lines
in one write**; a line is consumed only once its terminating
newline exists, so a half-written line simply waits.

**Confirm the run is alive before you send anything.** After a
run halts or completes, the `--web` process keeps serving (§1),
and `/directive` keeps returning `{"ok": true}` — queueing into a
channel nobody will ever service. Worse, the line stays pending:
a future `--resume` of that directory would consume it at its
first service point (the same trap as the hook wart, §5). Check
first: the tail of `progress.log` (no `RUN STOPPED` /
`RUN HALTED` / `RUN COMPLETE` yet) or `run_status: "running"` in
a single `/state.json` read.

### 3.2 Control actions — get the shapes exactly right

There are two different control surfaces and their shapes are not
interchangeable:

**`POST /control`** (the run's Start/Stop buttons):

```bash
curl -s -X POST localhost:8000/control \
  -H 'Content-Type: application/json' -d '{"action": "start"}'
curl -s -X POST localhost:8000/control \
  -H 'Content-Type: application/json' -d '{"action": "stop"}'
```

The key is `"action"` and the only values are `"start"` and
`"stop"`. Replies: `{"ok": true, "action": "start"}` or
`{"ok": false, "action": "<whatever you sent>"}`. A web `stop`
sets a flag the runner honours at phase boundaries, while paused,
and mid-phase via the frame hook (§3.5).

**Directive actions** (file or `POST /directive`):

```json
{"action": "pause"}
{"action": "resume"}
{"action": "stop"}
```

> **The §46 lesson, learned live:** a `{"control": "stop"}` line
> appended to the channel is audited **malformed** and ignored —
> the channel recognises only the `goal` / `quest` / `action`
> keys. The failure is safe (nothing moves, the audit says why),
> but the run does *not* stop. If you mean stop, send exactly
> `{"action": "stop"}`.

### 3.3 Goal directives — open-ended movement

```json
{"goal": {"target_map_name": "PewterCity", "reason": "detour"}}
{"goal": {"target_map": 3, "target_xy": [18, 31]}}
```

Goal schema (parsed by `directives.goal_from_json`; the same shape
the repo's supervisor log writes):

| Field | Required | Notes |
|---|---|---|
| `kind` | no | Only `"goto"` exists; anything else is refused at parse. Defaults to `"goto"`. |
| `target_map` | one of the two | Numeric map id; must exist in the world model (247 maps). |
| `target_map_name` | one of the two | **Exact world-model name**: `"PalletTown"`, `"ViridianCity"`, `"PewterCity"`, `"Route3"`, `"MtMoonB2F"` — no spaces, exact case. Unknown names are refused at parse. |
| `target_xy` | no | `[x, y]` tile on the target map; out-of-bounds is refused. Omit for "anywhere on the map". |
| `reason` | no | Free text, truncated at 200 chars; lands in the logs. Use it. |
| `optional` | no | Boolean; marks the goal a detour. |

Before anything moves, `validate_goal` judges the parsed goal
against **live RAM**: the player's map and tile, and the party's
current capabilities (badges, HMs, Fly/Surf/Cut availability are
all read from the game, not assumed). Refusals are semantic and
verbatim — expect strings like:

- `no route to CinnabarIsland without: fly, surf` — a route
  exists, but only with capabilities the party lacks right now.
- `no route to <Map> at all` — no route exists in the world model.
- `no journey to <Map> without: cut` — the map route exists but
  every tile-level journey is sealed by a Cut tree.
- `target (x, y) out of bounds`
- `goal already failed 2x in an unchanged situation; suppressing
  to break the loop` — the same goal kept failing with nothing
  changed; the loop-breaker refuses it (see §5).

An accepted goal pre-empts the storyline and executes through the
runner's own executor with **bounded re-proposal** (docs §45): up
to **30 attempts**, giving up after **3 consecutive attempts that
end on the exact tile they started**. Before every attempt the
goal is re-validated against live RAM — a goal that has become
satisfied returns success without another run; a goal the
validator now refuses stops the loop with that verdict.
`"blocked"` outcomes (event/macro geography the executor cannot
walk) are terminal, never retried. A blackout mid-journey is an
ordinary state change: the retry re-validates from the heal point
and walks again. When the goal completes (or fails), the
storyline resumes from wherever the player now stands — the
checklist planner re-derives the next step from RAM, so a
diversion is absorbed like a detour.

### 3.4 Quest directives — verified transactions

```json
{"quest": "heal", "args": {}}
{"quest": "travel", "args": {"town": "Fuchsia City"}}
{"quest": "catch_wild", "args": {"species": "mankey", "area": "Route 6"}}
```

`args` must be a JSON object (it may be omitted for arg-less
quests). A quest is a named, self-contained transaction from
`quests.py`: arguments are schema-validated, **every precondition
is RAM-checked before anything moves**, execution runs on the
proven leg primitives, and the **postcondition is RAM-verified**
before success is reported. Outcomes, in the audit's vocabulary:
`executed` / `failed` / `rejected` — where a **rejection is an
unmet precondition with the reason named**, e.g.
`rejected [owned] "PIDGEY is already owned…"`. A rejection writes
nothing and moves nothing.

The catalogue (this is `python3 quests.py --list`, abridged —
run it for the live version):

| Quest | Args | What it does / verifies |
|---|---|---|
| `dex_audit` | — | Read-only: owned vs the 124 solo-Red ceiling, obtainable species still missing. Never moves. |
| `heal` | — | Heal the party at the nearest reachable Pokécenter. Postcondition: every member at full HP. (From a town with a center it rides there; from elsewhere it needs a Fly carrier — its non-local default is Fuchsia.) |
| `travel` | `town` (required) | Fly to a visited town, e.g. `"Fuchsia City"`. Refuses: unknown destination, mid-battle, no party member knows Fly. Postcondition: RAM map is the destination. |
| `fund_e4` | `runs` (int, default 1, 1–3) | Elite Four money run(s): assemble at the Indigo lobby, run the gauntlet, come home healed. Refuses when a party member would hit a move-learn prompt inside the guard window. |
| `grind` | `target` (required: party slot 0–5 or species name), `to_level` (required), `area` (default `"mansion"`) | Prompt-aware Mansion switch-grind to a target level. All move replacements are DECLINEd; free-slot auto-learns are audited, not hidden. |
| `catch_wild` | `species` (required), `area` (optional map, e.g. `"Route 24"`), `allow_owned` (bool, default false), `max_encounters` (int, default 120) | Travel to the species' verified grass habitat (pokered encounter tables) and careful-catch one specimen. Refuses when already owned (unless `allow_owned`), and when the habitat can't be reached from here. |
| `catch_static` | `species` (required) | Catch a static encounter (Snorlax, the three birds, Mewtwo) **from its stance on its own map**, with a pre-engagement checkpoint and up to 3 attempts. **It does not travel between maps** — getting to the stance is leg work, and the refusal says so. |
| `safari_hunt` | `species` (required, one or more), `entries` (int, default 6, 1–6, ¥500 each) | Safari Zone hunt. **Unbaited throws only** (standing policy). Stops the moment every target is caught. |
| `game_corner` | `prize` (required species) | Grind the slots and redeem a prize Pokémon (vendor 2: Dratini 2,800 / Scyther 5,500 / Porygon 9,999 coins). Coin-Case cap aware; one redemption per call. |
| `trade` | `trade_id` (required) | An in-game NPC trade: `mr_mime`, `farfetchd`, `jynx`, `lickitung`, `nidorina`, `seel`, `electrode`, `tangela`, `nidoran_f`. The give species is brought into the party first (from a box if needed). |
| `evolve_stone` | `species` (required), `stone` (required item, e.g. `THUNDER_STONE`) | Stone-evolve a species; the stone may come from the bag or PC storage, the base from a box. |
| `revive_fossil` | `fossil` (required item) | Revive a fossil at the Cinnabar Lab (Helix → Omanyte, Dome → Kabuto, Old Amber → Aerodactyl). The fossil may start in PC storage. |
| `buy` | `item` (required), `qty` (required), `mart` (optional) | Buy at a mart that stocks it (stock + prices parsed from pokered). Travels by Fly + journey; verifies bag count and money in RAM. |
| `sell` | `item` (required), `qty` (required), `mart` (optional) | Sell at a mart clerk (Fuchsia default, or Saffron). Verifies the money delta against the pokered price (sell = half). |
| `box_switch` | `box` (required, 1–12) | Change the active PC box (post-HoF text-verified flow; the game saves on a switch). |

**Naming conventions differ per surface — copy, never guess.**
Goal targets use world-model names (`"PewterCity"`, `"Route3"`).
Quest args use display names (`town: "Fuchsia City"`,
`area: "Route 24"`), species by name (`"mankey"`), items in
pokered constant style (`THUNDER_STONE`). When in doubt, the
quest catalogue and the refusal messages tell you the wanted
form.

The same quest library is callable offline against a save state —
useful for checking what a quest would do before spending a live
boundary on it:

```bash
python3 quests.py --list
python3 quests.py --state work.state heal
python3 quests.py --state work.state travel "Fuchsia City"
python3 quests.py --state work.state safari_hunt tauros scyther entries=4
```

Exit codes: `0` ok, `1` failed, `2` refused. A refused quest
never writes the state file.

### 3.5 When things land — service points

Directives are not interrupts (except stop/pause). The runner
services the channel:

- **before every phase** (phase boundaries), and
- **between executor rounds** in the planner-driven stretches —
  the opening loop (phases 1–4) and the Vermilion loop.

The ported leg phases are **atomic**: a goal or quest that lands
mid-leg is picked up when the leg ends. Waits are usually seconds
at a boundary, but inside a long leg they can be minutes (a heal
injected during a grind leg waited 285 s in probe185). Multiple
directives are handled strictly in file order.

**Batch dependent directives.** Directives that arrive while a
service pass is already running are picked up by that same pass,
in file order, before the storyline continues. So when a second
directive depends on where the first one leaves the player,
**send them back-to-back as one batch**. This is not a nicety:
the storyline resumes the moment a diversion completes, and it
walks away. A heal sent ~20 s *after* a Pewter City goal
completed was serviced after the storyline had carried the
player back into Viridian Forest — and refused
(`no local center, no Fly carrier`). The same heal appended in
the same batch as the goal executed at Pewter's Pokécenter
seconds after the goal landed (both observed live, probe188).

**Pause** at a service point blocks there, polling the channel,
until `resume` or `stop`. Goals/quests received while paused are
queued and executed, in order, after the resume. Mid-phase, a
**frame hook** peeks at the channel ~4 times a second (peeking
never consumes): a pending **pause freezes emulation within ~1 s**
even inside an atomic leg, and a pending **stop raises a clean
halt within ~1 s** — the runner saves `stopped.state` and exits
as a requested halt. While a goal/quest directive is itself
executing, the hook stands down; that directive finishes first,
and anything that landed meanwhile is handled at the service
point immediately after, in file order.

## 4. Reading the verdicts

Don't guess from `/state.json` whether your directive worked —
read the record.

**`progress.log`** narrates every directive, prefixed `DIRECTIVE`:

```
DIRECTIVE ACCEPTED goto:2:None (PewterCity) - executing before the storyline continues
DIRECTIVE OUTCOME goto:2:None: executed - executor: complete after 3 attempt(s); at PewterCity (18,31)
DIRECTIVE REJECTED goto:40:None - validator: no route to CinnabarIsland without: fly, surf
DIRECTIVE ACCEPTED quest heal {} - executing before the storyline continues
DIRECTIVE OUTCOME quest heal: executed - party healed at PewterPokecenter
DIRECTIVE OUTCOME quest catch_wild: rejected - [owned] PIDGEY is already owned…
```

(A goal's key is `goto:<target_map_id>:<target_xy or None>` —
PewterCity is map 2.)

**`directives-audit.jsonl`** is the machine-readable record, one
JSON object per line:

```json
{"kind": "directive", "t": 1764547200.0, "ts": "2026-12-01T01:20:00+00:00",
 "source": "external", "directive": {"quest": "heal", "args": {}},
 "result": "executed", "detail": "party healed at PewterPokecenter"}
```

Two halt lines look alike and mean opposite things — learn to
tell them apart in `progress.log`: `RUN HALTED by directive stop
… state saved to <out>/stopped.state` is **your stop landing**
(the good one; `stopped.state` exists), while
`RUN STOPPED at phase N/34 <name> after 2 retries` is a **phase
failure** (no `stopped.state`; the run gave up on a phase, not on
you).

`result` is one of `executed`, `failed`, `rejected`, `queued`
(received while paused; runs after resume), `malformed`, or
`action:pause` / `action:resume` / `action:stop`. Goal executions
add one record per attempt —
`{"kind": "directive-attempt", "goal": "goto:2:None", "attempt": 2,
"result": "stuck", "detail": "executor: stuck: battle interrupted walk"}`
— so a diverted goal's whole retry history is inspectable. Goal
directives also appear in `supervisor_log.jsonl` with
`planner: "external"`, the validator's verdict and the outcome:
external supervision is measured exactly like the built-in
supervisor's. Boundaries that complete a diversion add a
`{"kind": "diversion-rebase", …}` row to the same audit file
(§5, durability).

## 5. Semantics you must internalise

**A refusal is semantic and final.** It is the validator or the
quest layer telling you a true fact about the game state: no
route without Surf, the species is already owned, the static
stands on another map and this quest does not travel. Read the
reason, change the plan. **Never retry a refused directive
verbatim** — the state hasn't changed, so the answer won't
either, and for goals the loop-breaker will start refusing the
repetition itself ("already failed 2x in an unchanged situation").

**Exactly-once.** Consumed lines are tracked by a byte offset
persisted in `<out>/directives.offset`; a `--resume` restart
continues where the previous process stopped and never replays
old directives. Malformed lines are consumed too (audited
`malformed`) — a bad line cannot wedge the channel. If the
channel file is *replaced* by a shorter one, the reader treats it
as a new lineage and starts from the top.

**The hook wart (§44).** Stop/pause enforced by the mid-phase
frame hook are *peeked*, not consumed: the halting process writes
no audit record for them, and the lines remain pending in the
file. A later run resumed in the same `--out` directory will
consume them at its first service point — **and a pending stop
will re-halt it there**. So when resuming from a hook-stopped
state, **rotate the channel file** (point `--directives` at a
fresh file, or start a fresh `--out`) unless you deliberately
want the pending actions to land. The same applies to any line
queued after the run finished (§3.1): pending is pending, whoever
left it there.

**`--resume` needs a checkpoint to resume from.** Before the
first phase completes there is none, and a `--resume` launch then
simply fresh-boots (the log says `START fresh boot`) and meets
the same failure again. Resume is a recovery tool for runs that
got somewhere; for a run that died in phase 1, fix the cause and
start a fresh lineage.

**Goals vs quests — the rule of thumb (§46.5).** Steer *movement
and open-ended errands* with goals: the executor walks the world
model, the retry loop absorbs battles and dialogs, refusals are
route-capability statements, and the player ends at the
destination you named. Steer *well-formed transactions* with
quests, after verifying their preconditions from RAM: they are
faster and safer when their assumptions match the situation
(a heal serviced in ~3 s with a verified postcondition; a catch
in 15 s with dex evidence) and brittle *at the assumption* when
they don't (a building-exit shape, a dungeon-only gateway table,
a habitat the generic ride can't reach). A quest also chooses
where the player ends up — heal leaves you on a Pokécenter
street — and the next phase's start assumptions don't know
about it. Check where a quest will leave the player before
spending a boundary on it.

**Diversion durability (docs §47).** A diversion that
**completes at a phase boundary** re-bases that phase's retry
checkpoint onto the post-diversion state: the runner writes
`checkpoints/<stem>-diverted.state` (e.g. `13-dojo-diverted.state`
superseding `13-dojo.state`; before any checkpoint exists,
`00-<phase>-diverted.state`) and retries — in this process and
on a later `--resume`, whose checkpoint discovery prefers the
`-diverted` file — resume from post-diversion reality. The
re-base is gated: the live state must read sane (not in battle,
not in dialog) and the save must succeed first; any gate failure
logs `DIVERSION RE-BASE skipped …` and degrades to the old
behaviour, never to a corrupt base. Every boundary that
completed a diversion leaves an audit row
(`{"kind": "diversion-rebase", "source": "runner", "phase": …,
"checkpoint": …, "superseded": …, "diversions": […],
"adopted": true|false, …}`) and a `DIVERSION RE-BASE` line in
`progress.log`. **Refused and failed diversions never re-base**
— their partial state is not a sanctioned timeline — and
diversion-free runs are untouched. Exactly-once survives
re-basing by construction: the consumption offset is persisted
during the service, before the re-base is considered.

Two limits to plan around. First, **mid-phase diversions do not
re-base**: a goal/quest serviced between rounds inside a phase
(opening / Vermilion loops) rides on that phase's own success
checkpoint, and if the phase then fails, its retry still goes
to the pre-phase base. Boundary completions are the durable
kind. Second, durability is not a promise that the next phase
will *succeed* from where your diversion left the player — the
phase's own entry contract still applies (docs §47.2: a
Route 6 catch re-based durably, but the Fuchsia phase's gate
wanted Saffron; a further travel goal closed the gap and the
phase completed in the re-based timeline, catch intact). What
§47 guarantees is narrower and sufficient: **a completed
boundary diversion is never silently rewound.**

## 6. Worked example — a complete minimal session

A fresh run, steered twice, stopped cleanly. (Timings are
headless-emulator wall clock; the opening phases take ~2 minutes
to reach the stretch used here.)

```bash
cd /path/to/pokemon-agent
mkdir -p run-ex-rom
cp /path/to/pokered.gbc run-ex-rom/   # fresh boot: a ROM copy with
                                      # NO pokered.gbc.ram beside it (§1)
export POKERED_ROM=$PWD/run-ex-rom/pokered.gbc

# 1. Launch, gated on Start so nothing moves before you're ready.
python3 play_full_game.py --out run-ex --web 8000 --web-manual \
    --directives run-ex/directives.jsonl &
sleep 2   # let the viewer come up

# 2. Start the run.
curl -s -X POST localhost:8000/control \
  -H 'Content-Type: application/json' -d '{"action": "start"}'
#    -> {"ok": true, "action": "start"}
#    Within seconds the log shows PHASE 01/34 intro OK and
#    checkpoints/01-intro.state exists. If instead intro FAILED
#    and the run STOPPED inside ~10 s, stop here and read §8.

# 3. Watch passively. DO NOT poll /state.json in a tight loop (§2).
tail -f run-ex/progress.log
#    … PHASE 03/34 boulder … (the player is crossing Route 2 /
#    Viridian Forest — a good moment to divert)

# 4. Divert — as ONE batch (§3.5): a goal to Pewter City, with a
#    heal quest riding behind it in file order. The heal depends
#    on the goal's end position (a Pokécenter town), so it must
#    be serviced in the same pass, before the storyline resumes
#    and walks the player back out of town.
curl -s -X POST localhost:8000/directive \
  -H 'Content-Type: application/json' \
  -d '{"goal": {"target_map_name": "PewterCity", "reason": "skill example"}}'
curl -s -X POST localhost:8000/directive \
  -H 'Content-Type: application/json' \
  -d '{"quest": "heal", "args": {}}'
#    -> {"ok": true}{"ok": true}   (queued — not yet verdicts)

# 5. Read the verdicts from the audit, not from hope.
grep '"kind": "directive"' run-ex/directives-audit.jsonl | tail -2
#    -> {"kind": "directive", …, "result": "executed",
#        "detail": "executor: complete after 3 attempt(s); at PewterCity (18,31)"}
#    -> {"kind": "directive", …, "result": "executed",
#        "detail": "party healed at PewterPokecenter"}
#    (Attempt counts vary — battles interrupt journeys; the retry
#    loop is the mechanism, not a malfunction. The per-attempt
#    "directive-attempt" records show every interruption. Sent on
#    its own ~20 s later instead, this same heal was refused from
#    Viridian Forest — batching is what makes it land, §3.5.)

# 7. Stop cleanly — the exact shape, via the directive door.
curl -s -X POST localhost:8000/directive \
  -H 'Content-Type: application/json' -d '{"action": "stop"}'
#    progress.log: RUN HALTED by directive stop …; state saved to
#    run-ex/stopped.state; resume with --from-phase … --state …

# 8. The viewer keeps serving after the halt — end the process.
#    Find YOUR runner by its command line (the bracket pattern
#    keeps the search from matching itself), then kill by PID.
#    On a shared machine, check the --out / --web in the line:
#    never kill a run you didn't start.
pgrep -af "[p]lay_full_game"
kill <pid-of-your-run>
```

To pick the run up again later:
`python3 play_full_game.py --out run-ex --resume` (checkpoints
and the directive offset carry over; already-consumed directives
do not replay).

## 7. Fences — read before your first directive

- **Localhost only, no auth.** The viewer, `/control` and
  `/directive` have **no authentication whatsoever**. The default
  bind is `127.0.0.1`; keep it. Never bind `--host 0.0.0.0`, port-
  forward, or tunnel the steering port off the machine unless
  every process on the receiving network is one you trust —
  anyone who can reach the port can steer, pause, or stop the
  run, and read its state.
- **There is no raw-input backdoor, and none may be improvised.**
  No endpoint injects button presses, edits RAM, or writes save
  states. Do not work around a refusal by attaching a debugger,
  hand-editing a state file, editing `directives.offset`, or
  forging audit lines. A refusal is information about the game,
  not an obstacle to route around; the correct response is a
  different proposal.
- **Append-only discipline.** Write directives as whole,
  newline-terminated lines at the end of the channel file. Never
  edit the consumed region, the offset file, or the audit.
- **One steerer at a time.** Two agents appending concurrently
  interleave in file order and share one audit; coordinate
  externally if more than one of you is steering.
- **Shared machines: runs are neighbours, not yours.** Other
  runs (other agents', other lineages) may be live on the same
  machine. Identify your own process by its `--out` and `--web`
  port before signalling anything (§6 step 8), and never kill,
  resume, or append to a run you didn't start.
- **Respect the run's lineage.** A run directory's checkpoints,
  offset and audit belong to one continuing run. Experiment in a
  fresh `--out`; resuming someone else's directory inherits its
  pending directives (see the hook wart, §5).
- **Permanent decisions are not yours to spend.** This channel
  moves the player and runs transactions; it does not consult
  you about storyline choices baked into the runner (starter,
  stone evolutions, one-of-two picks). If a human owns those
  decisions on a given run, they own them still — steering is
  not a mandate to override the run's brief.

## 8. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Fresh boot dies in phase 1: `PHASE intro … player naming did not confirm` | A stale battery save: PyBoy loaded `<rom>.ram` beside your ROM (§1). Boot from a ROM copy with no `.ram` sibling. |
| `--resume` fresh-boots and hits the same failure | No checkpoint exists yet — resume is meaningless before the first phase completes (§5). Fix the cause; start a fresh lineage. |
| No `directives-audit.jsonl` in the run dir | Nothing has been serviced yet — run files are created lazily (§1). Send a directive and wait for a service point. |
| Run wedged or crawling after you watched it closely | You polled `/state.json` too fast (§2 hazard). Restart from the last checkpoint (`--resume`) and file-watch instead. But if it fails identically with zero `/state.json` reads, polling wasn't it — read the failure line. |
| Directive "ignored", run never stopped | Wrong shape — check the audit for `malformed` (e.g. `{"control": "stop"}` instead of `{"action": "stop"}`), a missing trailing newline, or the wrong file (with `--web` and no `--directives`, the file is `<out>/directives.jsonl`). |
| `POST /directive` said `ok` but nothing happened | It queued. Goals/quests wait for a service point; inside an atomic leg that can be minutes. Watch `progress.log`. |
| Goal `rejected` | Read the validator's reason in the audit detail. It is a fact about capabilities/routes *now* — change the plan, don't resend. |
| Goal `failed` after many attempts | Read the `directive-attempt` records: `blocked` is terminal geography; a no-progress give-up means the journey isn't advancing from here. |
| Quest `rejected` | The detail names the precondition (`[owned]`, no Fly carrier, wrong map for a static…). Fix the state or pick another quest; a verbatim resend refuses again. |
| `heal` rejected: `cannot reach a Pokecenter from <Map> (no local center, no Fly carrier)` | At service time the player wasn't in (or in a town with) a Pokécenter and had no Fly carrier. Batch the heal behind the travel that puts them in a PC town (§3.5), or send it at a boundary where the player is already in one. |
| Quest `failed` | Preconditions held but execution or the postcondition failed; the detail says which. The run is unharmed — quests report failure as a result, never crash the storyline. |
| Resumed run halts immediately | A pending stop from the frame-hook wart (§5). Rotate the channel file. |
| Viewer still up after the run ended | By design. Kill the process. |
| `POST /control` returns `{"ok": false}` | Wrong body — it takes exactly `{"action": "start"}` or `{"action": "stop"}`. |
