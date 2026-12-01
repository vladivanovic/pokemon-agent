# Supervisor training pipeline

The deterministic stack plays Pokemon Red with no model at all. The
only place a model earns its keep is *supervision*: proposing the next
typed goal (and, later, recovering from stuck states). This pipeline
trains exactly that role — and it starts by **measuring** the stock
model, because the run logs are the training set.

```
LLMPlanner (stock model, validator in front)
    │  every proposal + verdict + outcome
    ▼
~/workspace/pokemon-play/supervisor_log.jsonl      (agent/supervisor_log.py)
    │  scripts/build_supervisor_dataset.py
    ▼
dataset/supervisor/{train,eval}.jsonl              (gitignored)
    │  scripts/train_supervisor_lora.py  (on the Orin, hermes_venv)
    ▼
LoRA adapter ──► serve behind LLMPlanner ──► validator still decides
```

## 1. Log (automatic when the LLM planner is in use)

`LLMPlanner` appends every round to the supervisor log: the exact
context the model saw, its proposal as typed JSON, the validator's
verdict and problems, whether the planner used the proposal or fell
back to the checklist, and — linked by `record_id`, via the executor's
outcome hook — whether the returned goal executed and succeeded.

Default path: `~/workspace/pokemon-play/supervisor_log.jsonl`.
Configure with `LLMPlanner(..., log_path=...)`, disable with
`log_path=None`. ChecklistPlanner runs never log.

## 2. Build the dataset

```bash
python3 scripts/build_supervisor_dataset.py --count 800 --seed 42
# -> dataset/supervisor/train.jsonl + eval.jsonl (95/5 split)
```

Two sources, one format — chat messages where the user turn is the
exact context dict `LLMPlanner` sends at inference time and the
assistant turn is `{"target_map_name": ..., "reason": ...}`:

- **Scenario synthesis (the oracle).** For each story step, states are
  synthesized along the route to it using the ROM world model —
  progression prefixes (badges, visits, HM moves a real run would
  have), plausible start maps and party compositions. The
  ChecklistPlanner proposes the goal; `goals.validate_goal` must
  accept it against its own state or the row is dropped. This is the
  same trick as the Metasploit tool-calling set: trajectories from a
  verified oracle, not scraped human play.
- **The supervisor log.** Proposals the validator accepted *and* the
  executor completed (`decision == "llm"`, outcome executed +
  success). Real distribution, verified labels. Rejected and failed
  proposals stay in the log as analysis material; they are never
  trained on as positives.

Rows are deduped on the full (user, assistant) payload, shuffled with
the seed, and split 95/5. The builder prints pool size, per-source
counts, and target-map coverage. Useful flags: `--variants` (state
diversity per step/start), `--log PATH` / `--no-log`, `--out DIR`,
`--eval-frac`.

## 3. Train (on the Orin)

Target stack is Hermes' `hermes_venv` (transformers 5.17 / TRL 1.15 /
PEFT 0.21.2 / torch 2.14.1+cu132). Base model `Qwen/Qwen3.5-4B` —
the same 4B class as the Metasploit run, so it can share serving.

```bash
# one-time: fetch the base weights (~8.8 GB) to models/Qwen3.5-4B
python3 scripts/train_supervisor_lora.py --download

# train: LoRA r=32, bf16, lr 1e-4, 2 epochs, max_len 4096,
# checkpoints every epoch under training_output/qwen_supervisor/
python3 scripts/train_supervisor_lora.py \
    --data-dir dataset/supervisor \
    --out training_output/qwen_supervisor
```

Supervisor examples are compact (a state summary in, one goal JSON
out), so 4096 tokens is generous and **no length ladder is needed** —
the ladder in the Metasploit run exists because those trajectories
*are* the skill; here they aren't. Training is assistant-only by
default (`--no-completion-only` opts out). Serving note from the
Metasploit pre-flight: the hybrid `qwen3_5` arch needs vLLM ≥ 0.32
(or the Mjolnir image) — the local vLLM 0.28 cannot serve it.

## 4. Evaluate before trusting it

Two gates, neither optional:

- **Held-out split.** `eval.jsonl` is never trained on; the trainer
  reports eval loss per epoch. Loss is a sanity check, not the gate.
- **Stuck-state battery.** Scripted scenarios (SimEmulator save
  states: mid-route, post-badge, low-HP, detour-eligible) where the
  fine-tuned supervisor proposes goals behind the *same* validator as
  production. Measure: valid-goal rate, and — the one that matters —
  did executing the goal actually advance the checklist step. Compare
  against the stock base model on identical states; the fine-tune
  only replaces the stock model if it wins there. This mirrors the
  Metasploit 4-test battery: a small functional gate aimed at the
  known failure modes, not a vanity metric.

A fine-tune that can't beat the stock model behind the validator
doesn't ship. The validator stays in front either way — training
improves proposals, it never gets a vote on what executes.

## 5. Orin run notes (2026-10-28): blockers and fixes

First real train on the Orin. The pipeline now runs end to end here;
what had to change, and why:

- **TRL 1.15 dropped `warmup_ratio`.** `SFTConfig` rejects it; replaced
  with `warmup_steps=24` (0.03 × the 800-example set). Committed.
- **fp32 AdamW states don't fit.** 4B base + AdamW keeps ~32 GB of
  optimizer state alone; the Orin OOM-killed the run twice (once at
  epoch 2, once at start). `optim="paged_adamw_8bit"` + bitsandbytes
  fits in ~16 GB total.
- **Broken Pillow poisoning imports.** The Hermes gateway exports
  `PYTHONPATH=~/.hermes/installs/<env>/venv/lib/python3.14/site-packages`
  ahead of everything, and that env's Pillow has no working `_imaging`
  for python 3.12. Any python that imports PIL here must run with
  `env -u PYTHONPATH`. (Also fixed by force-installing Pillow 12.3 into
  that env; do both.)
- **The Hermes worker cgroup OOM-kills background jobs at ~5 GB.** Two
  training runs died with exit 137 while the system had 40+ GB free.
  Long-running or memory-heavy jobs must launch OUTSIDE the worker
  cgroup: `systemd-run --user --unit=<name> ...` (verified: training
  peaked ~16 GB, no kills).
- **Base weights were already local.** The Metasploit project trained
  the same Qwen3.5-4B; use `--model-dir /home/vlad/models/Qwen3.5-4B`
  instead of re-downloading (~8.8 GB, both shards verified).
- **Epoch count.** The oracle task is deterministic; after one epoch
  eval loss was ~4e-06 with 100% token accuracy. Train with
  `--epochs 1` — the second epoch adds nothing but OOM risk.

Exact working launch (from the repo root):

    systemd-run --user --unit=pokemon-lora-train \
      --working-directory=$PWD \
      env -u PYTHONPATH /home/vlad/hermes_venv/bin/python3 \
      scripts/train_supervisor_lora.py \
      --model-dir /home/vlad/models/Qwen3.5-4B \
      --data-dir dataset/supervisor \
      --out training_output/qwen_supervisor --epochs 1

Dataset was built with: `scripts/build_supervisor_dataset.py --count
800 --seed 42` (scenario pool 1560 → 800 examples, 12 distinct target
maps, no supervisor-log rows yet). Output adapter: 260 MB r=32 under
`training_output/qwen_supervisor/final/` (gitignored - weights never
in git). Serving caveat unchanged: the hybrid qwen3_5 arch needs
vLLM >= 0.32, but transformers-direct works on the Orin and is what
the battery uses.

## 6. Stuck-state battery v2 results (2026-11-04): KEEP STOCK

Battery v2 (`scripts/stuck_state_battery.py`, 40 scenarios: 12
midroute / 8 postbadge / 8 lowhp / 12 control; both contenders through
`goals.validate_goal`; full rounds in the supervisor log at
`~/workspace/pokemon-play/supervisor_log.jsonl`, 160 records). Harness
anomalies from v1 (greedy brace parse, thinking preamble) fixed before
this run - the scores below are model behavior.

| family    | metric   | stock | adapter |
|-----------|----------|-------|---------|
| control   | valid    | 100%  | 100%    |
| control   | unstick  | 100%  | 100%    |
| control   | advance  | 58%   | 100%    |
| midroute  | valid    | 42%   | 0%      |
| midroute  | unstick  | 42%   | 0%      |
| postbadge | valid    | 50%   | 0%      |
| postbadge | unstick  | 50%   | 0%      |
| lowhp     | valid    | 50%   | 0%      |
| lowhp     | unstick  | 50%   | 0%      |

**Verdict: NO SHIP** (the rule: the adapter ships only if it beats
stock on unstick without losing validity or controls - it loses
unstick outright).

Failure classes, dominant first:
1. **Adapter: 28/28 stuck scenarios suppressed.** It always proposes
   the story step's goal - the exact goal that already failed twice -
   because the training set contains only failure-free oracle
   trajectories. Failure events in the context are out of
   distribution; the adapter ignores them and recites the checklist.
   Perfect checklist follower (control advance 100%), zero recovery.
2. **Stock: 15/28 suppressed** the same way, but 13/28 proposed a
   different valid goal - its base-model variety is what unsticks.
3. Controls: the stock returned a valid-but-wrong target 42% of the
   time (advance 58%); the adapter was exactly right 100%.

Path forward (waiting for go): the next training round must include
recovery rows - failure events in the context paired with a DIFFERENT
validated target. Sources: this battery's stock-recovery positives
(13, already in the log) plus a recovery oracle for the synthesizer.
Stock stays the default; logging stays on.

## 7. Round 2 (2026-11-04): recovery rows trained, battery 3 = SHIP

Round-2 dataset (`dataset/supervisor_r2/`, builder flags `--count 800
--seed 42 --recovery 240 --battery-train 12 --battery-holdout 4
--out dataset/supervisor_r2`): 800 failure-free originals + 240
recovery rows (midroute/postbadge/lowhp, failure events in context,
priority oracle: heal → Zapdos detour → retreat; every row validated
and different from the failed goal) + 12 real battery-stock recovery
rows. Mechanical audit: **0 of 240 recovery rows target the failed
goal**. 4 real rows held out (`battery_holdout.jsonl`) to audit
synthetic against real; trained **from base**, 1 epoch - continuing
from the v1 adapter would have started from its checklist collapse.

Seed arithmetic (corrected - the earlier draft said 13): the
supervisor log holds **31 battery-stock successes** (25 from battery
v2 - 13 stuck-family recoveries + 12 controls - and 6 from the first
battery run). Round 2 trained on 12 of that 31-row pool and held out
4; the remaining 15 rows stay in the log, unused.

Battery 3 (same 40 scenarios, same harness/scoring; stock and v1 rows
from battery v2, adapter v2 run fresh):

| family    | metric   | stock | adapter v1 | adapter v2 |
|-----------|----------|-------|------------|------------|
| midroute  | valid/unstick | 42% | 0%  | **83%** |
| postbadge | valid/unstick | 50% | 0%  | **100%** |
| lowhp     | valid/unstick | 50% | 0%  | **75%** |
| control   | valid/unstick | 100% | 100% | **100%** |
| control   | advance  | 58%   | 100% | **100%** |

**Verdict: SHIP.** v2 beats stock on unstick in every stuck family
(86% avg vs 47%) without losing validity, and controls hold at v1's
level (100%, advance included). Wiring v2 as the default supervisor is
a separate next go. Raw generations are not in git; the battery v2
rows are in the supervisor log at
`~/workspace/pokemon-play/supervisor_log.jsonl` (round results in
`training_output/*/adapter_v2_battery_results.json`, gitignored).

## 8. Live run (2026-11-05): PyBoy real ROM from probe138 chain head

Setup: chain head `probe138/after-surge.state` transferred from Vlad
(sha256 2f0d8da6a01fe46cf7281a3d93b1a94090faed217f62361a441fd7242a2b50
44 verified, 178,108 bytes), working copy `after-surge-work.state`
booted on PyBoy real ROM (Red, SGB-enhanced). Start verified from RAM:
VermilionGym (5,2), badges Boulder/Cascade/Thunder, party levels
31/15/21 (Wartortle/Oddish-Cut/Diglett as specified). Supervisor =
wired default (adapter v2, inline transformers-direct), logging on.
Budget: 25 goals / 45 min wall.

Run: 26 supervisor invocations, **all served inline:adapter - stock and
checklist never took over at the serving level** (the checklist did
step in 19 times inside LLMPlanner after validator rejections, the
designed inner chain). Outcomes: 1 executed goal (VermilionCity - the
executor walked out of the gym to the city, the run's only progress),
the rest failed against two executor limits: "no journey (portal-level
route) to target" - **the Diglett's Cave LAST_MAP exit-chaining gap,
live exactly as predicted** - on the supervisor's sensible
ViridianCity proposals, and "already at destination" on a same-map
proposal. Final RAM: VermilionCity (12,20), badges unchanged, party
unchanged (no battles). End: goal budget consumed; the run stopped at
the executor's movement limits, not the supervisor's - the proposals
were valid, the world model could not route them. The Diglett's Cave
chaining fix is the follow-up work this run points at.

## 9. LAST_MAP exit chaining fixed (2026-11-05, probe141)

Root cause: `journey()` propagated wLastMap with the engine's
generic rule only (WarpFound sets it when warping from an outside
map). But the Diglett's Cave lobbies - and the Underground Path
lobbies - assign wLastMap in their **map scripts** on entry:
`scripts/DiglettsCaveRoute2.asm` -> ROUTE_2,
`scripts/DiglettsCaveRoute11.asm` -> ROUTE_11, same pattern in
UndergroundPathRoute5/6/7/7Copy/8; Route22Gate assigns it
position-dependently (y<4 -> ROUTE_23, else ROUTE_22). Under the
generic rule the far lobby's LAST_MAP exit resolved back to the
entry-side map, Route 2 was never generated as a journey state,
and every through-cave journey returned None - the §8 failure.

Fix (`agent/world.py`): a `LAST_MAP_SCRIPT_MAPS` table mirroring
those scripts; journey seeds and updates wLastMap by script
assignment when the entered map has one (the tile-aware rule for
Route22Gate), the generic rule otherwise. `route()` untouched.
Tests 59/59 (4 new: through-cave journeys both directions, cold
start inside the cave, a lobby exiting to its own outside map,
ordinary building-exit regression).

Live (probe141, real ROM, RAM-verified): from a copy of the chain
head (original untouched, hash verified), exit gym, cut the gym
tree from the yard side (stand (15,19) facing north - the Surge
macro approaches from the city side), heal, then ONE continuous
executor journey Vermilion -> Route 11 -> Diglett's Cave ->
Route 2: the 6 planned steps above, 3 wild Diglett battles fought
en route via the run loop's battle/dialog recovery, arrival
Route 2 (12,10), party unharmed.

Still open (separate follow-up): Vermilion -> ViridianCity still
returns None. Route 2's cave-mouth pocket (y 2-21) is sealed at
tile level by the Cut-tree tile class, which tile-level journeys
don't model - the same class as the Vermilion gym tree. The
supervisor's ViridianCity proposals would route once the journey
can pass the far side of Route 2 (or once a Flash leg targets
Route 2 itself).

## 10. Cut-tree traversal (2026-11-05): trees are journey steps, not walls

The §9 remainder is closed. Tile-level journeys now model Cut
trees as capability-gated ACTION steps.

Identification (data, not hardcodes): the engine checks ONE tile
id per tileset when Cut is used (engine/overworld/cut.asm UsedCut:
$3D on OVERWORLD, $50 on GYM; $52 grass is walkable already and
deliberately excluded). build_walkability.py emits `cut_trees`
per map - the cell whose bottom-left quadrant sample (the value
wTileInFrontOfPlayer takes when facing that cell) equals the
tileset's cut id. 35 face cells across 16 maps, matching the
game's known trees (Route 2 x6, Fuchsia x4, Celadon Gym x3 - the
GYM rule is real: Erika's gym grows them indoors).

Model (agent/world.py): a tree is a 2x2 BLOCK (the engine's
CutTreeBlockSwaps replaces it whole); GameMap.cut_blocks maps
every block cell to its face. In the tile BFS a block's
non-walkable cells are solid while the tree stands (a block cell
whose own tile is passable ground stays ground - the engine's
collision is per-tile); with the "cut" capability the block is
entered only through its face, and from the face the rest of the
block is passable. journey() splits a ("cut", map, face) step out
of any walk path that enters a tree, stance first, in path order -
a journey may fell several trees. Without the capability,
journey_missing_capabilities / missing_capabilities (tile-aware
form) name "cut", and validate_goal rejects a Cut-sealed goal
with that diagnosis instead of waving it through to a stuck.

Execution (agent/executor.py, agent/pyboy_emu.py,
agent/emu.py): the Executor owns _cut_done - faces cut this map
visit, pruned the moment another map is current (trees respawn
on map reload, engine semantics; even a gatehouse hop resets the
previous map's record). A ("cut", ...) step - and, belt-and-
braces, any walk path stepping onto a standing face - runs
_cut_tree: face the tree, then the backend's field_cut verb with
the cutter and submenu index derived from RAM party data (first
mon knowing Cut; its field-move rank in its own slot order,
pokered GetMonFieldMoves). PyBoyEmulator.field_cut is the
generalised gym-tree macro (START -> POKEMON -> mon -> CUT,
menus steered by RAM cursor bytes); SimEmulator.field_cut models
the same contract (facing + face cell + mon knows Cut) so the
whole loop is testable without a ROM.

Tests: 67/67 (8 new: data identification + block expansion, tile
seal/open, Vermilion -> Viridian journey with ordered cut steps,
capability diagnosis, validator reject/accept, sim end-to-end
executor run felling both Route 2 trees, no-Cut blocked run).

Live (probe142, real ROM, RAM-verified): from probe141/
route2.state, ONE executor ride Route 2 -> Viridian City on the
planned 8 steps - cut (15,22) out of the cave pocket, gatehouse,
cut (12,68) at the south end, cross - arriving ViridianCity
(17,4), party unharmed, both cuts performed by the executor from
its journey steps (no hand-driven cutting). The supervisor's §8
ViridianCity proposals are now executable end to end.

Read-only aside (same probe, RAM wPokedexOwned): 4 species owned
- Squirtle, Wartortle, Oddish, Diglett. The Route 2 aide's HM05
Flash needs >= 10, so a catching detour is a decision for Vlad
before any Rock Tunnel leg.

## 11. Catching detour + HM05 Flash (2026-11-06, probe143)

The Route 2 Gate aide gates HM05 Flash on 10 owned species
(scripts/Route2Gate.asm); the chain head's dex held 4. The
detour caught the six cheapest neighbours of Viridian City,
all Lv3, all verified in RAM (stored count, dex count, and
the receiving list):

- Route 22 grass: Spearow (9 balls - unlucky; the ride math
  below says ~3 is par), Nidoran (m) (2), Nidoran (f) (2) -
  party slots 4-6, filling the party.
- Route 1: Rattata (2), Pidgey (3) - both to Box 1.
- Route 2 south grass: Weedle (2) - Box 1. Dex 4 -> 10.

Balls are thrown at full HP on purpose: nothing in this party
can weaken a Lv2-6 wild without one-shotting it, and the Gen 1
formula caps at ~1/3 per ball at catch rate 255 regardless
(item_effects.asm: at full HP the shake value X is 85). 20
balls thrown across the six catches, 10 left; the only money
spent was a 2-ball top-up (2450 -> 2050) that doubled as the
live test of the buyer port below.

Ported into run_real.py (the probe drove the ported code, not
a private copy):
- _catch_any(emu, ex, want_set): multi-species grass hunts,
  box-aware - success is the STORED count (party + box,
  _stored_count) ticking, so hunts keep working after the
  party fills at 6. _catch_species is now a wrapper with the
  probe115/126 call shape. _catch_epilogue's completion test
  moved from party size to stored count for the same reason.
- _catch_current(emu): catch the mon already in front of you
  (a walk interruption that IS the target gets caught, not
  fled). Its throw ride is the pass's real find: in the item
  effect's order - catch text, dex flag, ShowPokedexData,
  AddPartyMon/SendNewMonToBox, remove ball - a first-of-
  species catch parks on the full-screen Pokedex page BEFORE
  the mon is filed. The page is not a dialog (in_dialog reads
  False) and only a plain A/B press dismisses it, while the
  stored count cannot tick until it is gone: wait-for-count-
  before-pressing deadlocks with the catch already made
  (probe143's first hunt22 sat on Spearow's dex page for the
  full 280 s timeout). The ride presses A through everything
  that is not a live decision menu (throw text, shakes, the
  enemy turn, the dex page) and stops when menuY 14 is
  genuinely back (broke free). The old single-species hunter
  survived this by press-spam luck in _throw_ball's steering.
- _dex_owned_count / _box_count readers (wPokedexOwned /
  wBoxCount), unit-tested against a fake emulator.
- buy_poke_balls(..., mart=None): the Vermilion buyer
  retargeted - every mart shares the counter layout (clerk
  (0,5), stance (2,5) facing left); exercised live at Viridian
  Mart (28 -> 30 balls, count-verified per press as before).
- collect_flash(emu, ex): the aide scene - dex gate checked
  first (a refusal leaves the bag untouched, so no false
  positives), ride to Route2Gate, talk from (2,4) facing left,
  verified by HM05 appearing in the bag.

Live result: collect_flash returned True on the first ride;
final state probe143/flash.state stands in Viridian City with
the party healed - dex owned [Squirtle, Wartortle, Weedle,
Pidgey, Rattata, Spearow, Nidoran (f), Nidoran (m), Oddish,
Diglett], HM05 in the bag untaught (nobody in the story party
is a sensible Flash carrier yet; Oddish can learn it if a
carrier is wanted for Rock Tunnel), TM24 unspent, story
party untouched in slots 1-3. Tests: 73/73 (67 + 6 new
counter tests). Not done, deliberately: teaching Flash,
Rock Tunnel, and any nickname for the new catches (the
epilogue's verified NO held - all six carry species names;
box catches are never offered the prompt at all,
item_effects.asm SendNewMonToBox).

## 12. Rock Tunnel (2026-11-06, probe144): the carrier that couldn't, tile-pair collisions, and a ladder zigzag

Premise correction first, because it changes the leg: section
11's closing claim that "Oddish can learn it" is WRONG. Oddish's
tmhm learnset in pokered (data/pokemon/base_stats/oddish.asm)
lists Cut, not Flash, and the game's own CanLearnTM screen for
HM05 reads NOT ABLE for all six party members (probe144 evidence
screenshot 00-hm05-compat-all-not-able.png). Oddish had a free
move slot all along - the blocker was compatibility, not slots,
so no move-delete flow was ever needed (and none was used;
nobody's moves were deleted this leg). The full Gen 1 Flash
learnset is 27 species; the reachable one was Voltorb. Recovery
adopted: catch Voltorb on Route 10, PC-swap it in for Spearow
(a Lv3 detour catch, not story party), teach Voltorb instead.
Oddish finishes the leg exactly as it entered it: [Absorb,
PoisonPowder, Cut]. Cut was never at risk.

Road taken (all planned executor journeys): Viridian ->
Diglett's Cave -> Vermilion (heal), Vermilion -> Cerulean via
the Underground Path (heal; Saffron's gates stayed shut and
unexploited), Cerulean -> Route 9 -> Route 10 -> Rock Tunnel
Pokecenter (heal). Mt. Moon's interior was NOT needed - the
planner's road goes under/around it - though it still plans
cleanly offline. Route 9 is a genuine gauntlet: Wartortle
reached the tunnel-side center at 4/93 HP. The stock battle
policy (SmartFightPolicy) wedges on its trainers - 500-press
battle caps, party bleeding, then frozen with dialog up - so
every ride in this leg escalates battles to _BattleDriver
bursts (ported as _ride_battling).

Shopping lesson, learned expensively (10 extra balls, money
drained to Y50 before the canary tripped): in a mart, the
cursor bytes change meaning per stage - menuY 1 is
BUY/SELL/QUIT (index 1 is SELL), menuY 4 the item list, menuY
8 quantity/confirm. The ported buy_mart_item is stage-gated
and aborts if the Poke Ball canary count moves. Loadout that
crossed: 9 balls, 5 Potions, 2 Antidotes, 3 Repels (the
Repels and extra Potions came from a deliberate second
Cerulean run - see attempt 2 below).

The tunnel took three attempts, and each failure taught the
model something:

- Attempt 1 (tile-walk with a persistent blocked set): 1F
  clean, most of B1F crossed, then the party WIPED - pure HP
  attrition across ~15 battles (the diagnostic run with no
  supplies showed the same curve: Wartortle 96 -> 4 HP without
  facing anything individually dangerous). Blackout respawn
  at the Route 10 center, healed, money halved to Y2,955.
  Reported as the brief's contingency allows: recovered and
  re-attempted.
- Attempt 2 (after the Cerulean resupply): SEALED in B1F with
  six tiles blocked - (26,30) and (20,21) are STAY trainers
  standing on the through-path (Pokemaniac, Super Nerd), but
  (13,28), (16,28), (19,16), (19,22) were the tell. Root cause
  found in the engine source: TilePairCollisionsLand
  (data/tilesets/pair_collision_tile_ids.asm) forbids crossing
  between CAVERN tiles $20 and $05 in EITHER direction
  (CheckForTilePairCollisions matches standing/front in both
  orders - an elevation rule), and the check reads the same
  bottom-left cell sample the walkability grid is built from.
  The model's B1F path crossed $20 -> $05 at (14,28) ->
  (13,28) and the game simply refuses the step. (One of the
  six, (16,28), is plain floor - its "refusal" was a trainer
  engagement cancelling the step, the Super Nerd at (14,28)
  facing the corridor.)
- The fix is in the model, not the scene: build_walkability.py
  now parses TilePairCollisionsLand and emits the per-cell
  sampled tile ids + forbidden pairs for the 24 CAVERN/FOREST
  maps (regeneration is purely additive - every walk grid,
  warp and connection is byte-identical), and agent/world.py's
  _bfs_steps refuses a plain step whose sampled pair is
  forbidden (ledge jumps skip the check, as in the engine;
  Cut tilesets have no pair entries). Warp-reachability deltas
  vs the old model are confined to pair-tileset maps and match
  pokered's elevation geography (Mt. Moon B2F's two sections
  really do join only via B1F). With the rule, B1F's east and
  west clusters are correctly unreachable from each other
  inside B1F.
- Attempt 3 (pair-aware routes): the real road is a LADDER
  ZIGZAG - 1F door (15,3) -> east ladder (37,3) -> B1F (33,25)
  -> north ladder (27,3) -> 1F (5,3) -> mid ladder (17,11) ->
  B1F (23,11) -> west ladder (3,3) -> 1F south (37,17) ->
  south exit (15,33) -> Route 10 (8,54). It executed with zero
  pair refusals. Flash verified in RAM both ways: entry
  wMapPalOffset = 6 with screenshot mean brightness 5.4; after
  Flash, offset 0 and brightness 93.7. The toll concentrated
  in 1F south (Hiker teams; the lead was Potion-topped at
  4/116, 24, 42, 18, 38 HP - all 5 Potions spent), and
  Wartortle evolved into Blastoise at Lv36 mid-crossing (dex
  11 -> 12). Exit state: Blastoise 28/116, money Y7,820.

The last hop had its own machinery lesson: ride_robust
orbited Route 10's south corridor for 15+ minutes and
Executor._follow_tiles then wedged silently on it in two
further runs (its inner loop can spin without a StuckError
when a press keeps changing state without reaching the
target; the Super Nerd engagement at (14,64) is the local
suspect, not fully isolated). The corridor was finally
walked with a hand-rolled single-step walker (bounded
presses, every step proven by RAM coordinates, ported as
_step_walk_to) under a fresh Repel. Blastoise FAINTED in the
Super Nerd's fight on that corridor - the party won it
(+Y1,000) and walked into Lavender Town with the lead down,
then healed at Lavender's Pokecenter. No second blackout;
the faint is a faint, reported as one.

Model decision - Flash is NOT a capability gate in the world
model: wMapPalOffset is palette-only in the engine, darkness
changes nothing mechanical, and RAM navigation does not read
the screen, so gating journey() on "flash" would model a
constraint the game does not have. Canonical play is enforced
at the scene level instead: traverse_rock_tunnel uses Flash
on entry and verifies wMapPalOffset 6 -> 0 before walking.

Ported to run_real.py: rock_tunnel_leg (the chain above,
stage-idempotent), traverse_rock_tunnel, teach_flash
(free-slot only - the delete flow stays unported, as with
TM28's lesson), use_flash (via PyBoyEmulator.field_flash;
field_cut's menu driver is now a shared _field_move in
agent/pyboy_emu.py, with a matching SimEmulator.field_flash),
buy_mart_item + CERULEAN_MART_LIST, catch_voltorb,
pc_swap + _open_pc (Bill's PC told from the PC main menu by
wMaxMenuItem 0xCC28 - max 4 vs max 3 at the same menuY),
_walk_tile_leg (persistent-blocked interior walker with the
engage fallback and blackout as a distinct outcome),
_step_walk_to, _ride_battling, use_repel, _field_heal_lead.
Fidelity: the scenes are faithful ports of the probe-proven
flows; the tunnel legs' routes now come from the pair-aware
model (unit-tested + offline-verified) rather than the
probe's offline graph. rock_tunnel_leg as a whole has not
been cold-replayed end to end.

Final state: probe144/lavender.state - Lavender Town,
party healed at its Pokecenter. Blastoise Lv36, Oddish Lv15
[Absorb, PoisonPowder, Cut], Diglett Lv22, Nidoran (m) Lv3,
Nidoran (f) Lv3, Voltorb Lv16 [Tackle, Screech, FLASH]; box
holds Weedle, Pidgey, Rattata, Spearow; capabilities cut +
flash; dex 12; 9 balls; Y8,820; TM24 still unspent; no
Saffron, no Pokemon Tower, no Celadon. Tests: 77/77
(73 + 3 world pair-rule tests + 1 Sim field-flash test).
Save states stay out of git as ever; the chain head moves
to the Orin by hand with its sha256.

## 13. Celadon + Erika (2026-11-06/07, probes 145-147): the Fire counter, a stone, and a grind

The road west worked as planned journeys from the tunnel
chain head: Lavender -> Route 8 -> Underground Path -> Route 7
-> Celadon City, then the gym interior through all three tree
faces as planner Cut steps. All seven gym trainers were beaten
along the way (event flags 426-432 verified set in RAM).

Shopping, all RAM-verified: 5x Super Potion (Y3,500) and 4x
Great Balls (Y2,400) at Mart 2F (clerk 1, stand (5,5) facing
up); one Fresh Water (Y200) from the roof vending machine -
the Saffron guards' drink (Gen 1: one drink to any guard opens
every gate). Money in: Y8,820 + Y330 (a Route 8 trainer).

The matchup math came from pokered data, not vibes: Blastoise
cannot solo Erika. Its Water damage is Grass-resisted (~21/hit
on the aces) while Razor Leaf crits near-always in Gen 1
(~70/hit back). The counter was always going to be Fire:
Growlithe, caught on Route 8 with the first ball thrown
(dex 12 -> 13), Nidoran-F boxed for it.

What failed, in order (five blackouts across the leg):

1. Gym trainer #1 (probe145): the party walked in under-level
   for the room and the lead fainted mid-clear.
2. Erika, attempts 1-2 (probe145): Growlithe switch-training
   turned out to be economically broken in Gen 1 - a mon that
   faints earns NO XP and shared XP is halved, so the trainee
   plan starved. What actually levelled Growlithe (16 -> 18,
   Ember learned) was leading and soloing Route 24 grass via
   a new party_lead reorder helper. Erika still won: Ember at
   Lv18 is not enough (below), and the Lv40 Blastoise closer
   is resisted.
3. Erika, attempts 3-4 (probe146, post-stone): see below.

Two battle-driver bugs were found by the failures and fixed
in b905d04 (suite 80/80): the faint-pick wedge (a stale
signature branch pressed A on a fainted mon forever) and
_ranked_move_fn's 0-PP fallback (it returned slot 0 at 0 PP,
wedging battles on the "no PP" text; it now falls back to any
PP'd move).

The Fire Stone was Vlad's decision (2026-11-07), taken with
its permanent cost on the table: Arcanine's Gen 1 level-up
learnset is EMPTY, so evolving forfeits Growlithe's Lv50
Flamethrower for good; Fire Blast remains available later as
TM38. Bought at Mart 4F (Y2,828 -> Y728, exact delta verified);
Growlithe -> Arcanine Lv18 (dex 13 -> 14).

Correction, stated plainly: the numbers that pitched the
stone were wrong. Arcanine at Lv18 has 63 max HP, not the
~86 estimated (a stone evolution adds only the stat delta:
+12 HP), and Ember lands ~21-24 per hit on Erika's ~85 HP
aces - about four hits each - into ~28-damage Razor Leaf
crits it can only tank two of. Two more blackouts followed
(money Y728 -> Y364 -> Y182; Pokecenter heals are free, and
the lineage parked healed at probe145/p9-failed.state).

The grind was also Vlad's call (2026-11-07): Arcanine to
~24-25 on Route 24, then re-fight. probe147 first found a
third machinery bug: probe145's party_lead hard-codes the
party submenu's SWITCH entry at item 1, which is only true
for mons with NO field moves - the submenu prepends the mon's
field moves (Oddish's reads CUT / STATS / SWITCH / CANCEL),
so for Oddish item 1 is STATS and the "reorder" silently
opened the stats page. (The failed arrange saved
probe145/g-travel-failed.state, poisoned mid-STATS-page; do
not build on it.) SWITCH sits at 1 + (field moves known);
the port computes it (_switch_menu_index) and verifies the
swap by the party order afterwards.

The grind itself: 11 per-map hop rides to Cerulean (drink
re-verified in the bag after every hop), arrange
[Arcanine, Blastoise], then Arcanine led and soloed Route 24's
Lv12-14 grass - 132 battles, Lv18 -> Lv25, ~4.5 minutes of
emulation, checkpoints saved per level. Exactly one heal
trip, and it was PP-driven, not HP (at Lv23: 58 HP but only
4 damaging PP left; Ember's 25 PP is the grind's real
budget). Per the mission rule, Lv25 was the target and 24
the floor; it stopped at 25 because that was the target.

The fight at Lv25 took ONE attempt. Arcanine soloed all
three (Victreebel Lv29, Tangela Lv24, Vileplume Lv29) on
Ember, levelled 25 -> 26 mid-fight, and ended at 60/91 HP;
Blastoise - arranged second precisely so the driver's
first-healthy replacement pick would find it - was never
needed. Payout Y2,871 (money Y182 -> Y3,053). Rainbow Badge
verified in RAM (badges Boulder/Cascade/Rainbow/Thunder;
Erika event flag 425 set), TM21 Mega Drain received. Blastoise
picked up Lv41 fighting intercepts on the road home.

The drink incident, flagged plainly: in an abandoned scratch
lineage (p5-failed4, never the chain), a single multi-map
journey execution diverged from its plan, rode through a
Saffron gatehouse, and the guard auto-took the Fresh Water,
stranding that lineage in Route 8's west pocket. The live
lineage used per-map hop rides throughout, its drink was
re-verified in the bag after every gatehouse-adjacent hop,
and Saffron was never entered. The drink is still in the bag
at the chain head (RAM-verified).

Machinery gaps banked by this leg:

- Multi-map journey EXECUTION can diverge from the planner's
  route (the gatehouse ride) - intercity travel is per-map
  hop rides now (_hop_ride).
- Celadon Mart's elevator defeats single multi-warp journeys
  (they spin) - floor-chained rides, one warp at a time.
- _use_bag_item_on_mon returns with the bag menu still open;
  callers must close menus or the next walk desyncs.
- in_dialog flickers under the letter-printing delay, so text
  rides need a two-poll clear test (_ride_text).
- Sight trainers are engaged by _walk_fighting, not raw
  _walk_to, which can thread a sight line without triggering.
- Evolution rides press A only: B cancels a Gen 1 evolution.
- The battle driver still has no mid-battle item path; the
  4 Super Potions rode out the whole leg unused (field
  top-ups only, via _maintain_party).
- drive_battle's entry print reads a stale enemy-species byte
  (cosmetic, also noted in S12); read_state is the truth.

Ported to run_real.py: celadon_leg (the winning route:
road west -> catch_growlithe -> pc swap -> Mart 2F resupply
-> buy_vending_drink -> Fire Stone -> evolve_with_stone ->
grind_route24 to 25 -> beat_erika), beat_erika (flag-verified
trainer worklist, heal trips, _maintain_party,
_challenge_gym_trainer, _gym_heal_trip), catch_growlithe,
buy_vending_drink, evolve_with_stone, grind_route24,
_hop_ride, _walk_fighting, _drive_battle_typed,
_typed_move_fn (+ _MOVE_INFO/_TYPE_CHART generated from
pokered - the raw-power ranker cannot see Ember > Bite into
Grass), party_lead + _swap_party_slots + _arrange_front with
the _switch_menu_index fix, and buy_mart_item generalised
with stand/face (Celadon lists CELADON_MART2F_LIST /
CELADON_MART4F_LIST). One deliberate divergence: the ported
trainer phase leads with the ground Arcanine rather than
replaying the historical Blastoise-plus-trainee order - the
segments are probe-proven, the composition follows the
winning route, and celadon_leg as a whole has NOT been
cold-replayed end to end. Tests: 90/90 (80 + typed-ranker,
effectiveness, switch-index and damaging-PP tests).

Final state: probe145/celadon.state - Celadon City, party
healed at its Pokecenter. Arcanine Lv26 [Bite, Roar, Ember],
Blastoise Lv41, Diglett Lv22, Nidoran (m) Lv3, Voltorb Lv16
[Flash], Oddish Lv23 [Cut]; box holds Weedle, Pidgey,
Rattata, Spearow, Nidoran-F; badges Boulder/Cascade/
Rainbow/Thunder; dex 14; Y3,053; 8 Poke Balls, 4 Great
Balls, 4 Super Potions, Fresh Water x1, TM21 in the bag,
TM24 still unspent; Saffron never entered.
sha256 8e58b3dfe0c49016e96ad52f2204960b2e0c48eafc0d54b7e31b2e93ae3c85c3.
Save states stay out of git as ever; the chain head moves
to the Orin by hand with its sha256.

## 14. Rocket Hideout (2026-11-07, probe148): learned-graph navigation, the elevator, and Giovanni

The Game Corner poster route needs no coins: beat the Rocket
guarding the poster (Raticate/Zubat Lv20, +Y600), ride his
scripted exit, then examine the poster — its text_asm sets
EVENT_FOUND_ROCKET_HIDEOUT (441) only after the "Hey! A switch
behind the poster!?" text is advanced through, and swaps in
the staircase block. Ported as `rocket_hideout` /
`beat_giovanni_hq` in run_real.py (faithful ports of the
probe flow, not cold-replayed end to end).

Navigation is the section's real content. The shipped indoor
grids are not reliable at cell granularity in the FACILITY
tileset: a block's four quadrants mix floor and machine tiles,
so a per-cell sample lies both ways (B2F's strip: (25,8) and
(26,8) are floor, (24,8) is a wall, whatever the grid says),
B4F's grid is the all-open coherence fallback, and B2F/B3F
arrow tiles relocate the player by script (per-map
map_coord_movement tables: RLE joypad lists played in reverse
db order with input ignored). The hideout is therefore
navigated empirically by `explore_nav`: one press, settle
until the spin runs out, read the landing cell from RAM, and
record the edge (cell, dir) -> landing | wall | warp in a
per-map graph. BFS plans over observed edges only; frontier
steps expand the graph toward the target, using the model
grid only as a prior (model-wall +6, arrow cell +10, never
speculate onto a warp cell). Arrow rides are deterministic,
so a recorded ride replays exactly. Recorded walls may be
re-probed once per call at +80: doors change state, and B4F's
office door was first recorded shut, then walked through
after its guards fell — the door blocks swap via the map
script's load callback, which has run by the time the second
guard's battle ends. One honest failure: the B2F Nugget
(16,8) was attempted twice and abandoned — stepping off the
strip drops into the south-west arrow pocket, whose learned
component is a dead end for the stances around the ball;
optional loot, not worth the maze. A general spinner model
for the world model would need the map_coord_movement tables
compiled in as forced-move edges (entry cell + simulated
joypad RLE -> landing cell, chainable), plus per-quadrant
(tile-level, not block-level) passability for FACILITY
interiors — the learned graph is the empirical stopgap.

The elevator protocol, cracked in one attempt from a saved
cab state: panel bg at (1,1), stance (1,2) facing up (the
(2,1) stance is itself a door warp); the floor menu is
steered by wCurrentMenuItem (B1F/B2F/B4F = 0/1/2); choosing
a floor rewrites the door warps' destinations, and stepping
north out lands on the matching floor's door cell (B4F:
(25,15)). It refuses without the LIFT KEY in the bag.

Floor notes. B1F: no arrows; the NE stairs hop (23,2) avoids
all five Rockets — only Rocket5 (28,18) was fought, on the
way out, because he guards the elevator room's door. B3F's
two Rockets both fell to arrow-ride sight lines during the
crossing. B4F's west side: Rocket3 (11,2) drops the LIFT KEY
ball at (10,2) when talked to *after* his battle (event
1702); TM02 Razor Wind (9,4) and an HP Up (10,12) were the
cheap pickups. The office guards Rocket1 (23,12) / Rocket2
(26,12) have sight range 0 — they fight only when talked to.
Giovanni (25,3) stands behind a 2x2 desk: cells (24-25,4-5)
are wall tiles (block $47), and FACILITY's only counter tile
($12) is not among them, so there is no talk-over — he is
talked to from the north room at (26,3), reached around the
desk's west side. His Kangaskhan fainted Blastoise, which
had entered at 81/139 after a no-heal hideout run; Arcanine
closed the fight (event 1703). The SILPH SCOPE ball at
(25,2) was taken from his own cell (25,3) once he left.

Two tooling bugs found and fixed on the way. (1)
`_swap_party_slots` steered the START menu to item 3 (the
trainer card) — the port of probe147's helper drifted from
its source, which uses item 1 (POKEMON); every live swap
failed until `START_MENU_POKEMON = 1` was pinned with a
test. (2) Event-id counting from event_constants.asm is a
trap twice over: the file uses const_def/const_next (not
const_event), and a bare `const_skip` still advances the
counter. The hideout ids used here are anchored on
EVENT_67F = 1663 by construction and on wEventFlags diffs
between probe saves (B2F trainer = 1665; B3F = 1681/1682;
B4F = 1698/1699/1700, door 1701, key drop 1702, Giovanni
1703).

Chain: probe148/scope.state — Celadon City outside the PC,
party healed (Blastoise Lv43, Arcanine Lv27, Diglett Lv22,
NidoranM Lv3, Voltorb Lv16 Flash, Oddish Lv23 Cut), money
Y12,194, bag: 8 Poke Balls, 4 Great Balls, 4 Super Potions,
Fresh Water x1 (unspent, Saffron untouched), LIFT KEY,
SILPH SCOPE, TM02 + TM21 + TM24 (all unspent), HP Up.
Tests 97/97.
sha256 df1ebb8ec263e707094123273d5dee464ce2f5c46e0863d31f62cad202d125c6.
Save states stay out of git as ever; the chain head moves
to the Orin by hand with its sha256.

## 15. Pokemon Tower (2026-11-07, probe149): fleeing wilds, a miscounted event block, and the Poké Flute

Travel first, because it is the discipline that keeps paying:
Celadon -> Lavender went as six per-map hop rides through the
Underground Path (Route 7 -> UP Route 7 -> WE path -> UP
Route 8 -> Route 8 -> Lavender), the Fresh Water re-verified
in the bag after every hop, Saffron never entered, money
untouched (no battles at all on the road).

The climb's new machinery is `flee_wild`, threaded through
`_drive_battle_typed` / `_walk_fighting` / `explore_nav` /
`talk_fight_event` with the default OFF everywhere. Wild
battles are told from trainer battles by wIsInBattle
(0xD057: 1 wild, 2 trainer); a wild battle is fled with
`_run_away` (two attempts, then fight). In the probe every
wild battle was escaped - 72 fled on 5F alone, where the
learned-graph approaches step a long time in Gastly grass -
and none had to be fought. Gen 1 type trivia the typed
ranker needed no help with, but worth writing down: Bite /
Scratch / Cut / the 100-power Normal move are all NORMAL
and bounce off Ghost; Water, Ember and Dig all hit
Gastly's Ghost/Poison fine.

Event ids bit us again, differently. The Tower block was
first computed 2 too high (rival at 241) because
event_constants.asm line 67 is `const_next $F0 - 2` - an
EXPRESSION, which a plain-number parser silently skips.
The beaten rival exposed it: his save's wEventFlags diff
flips exactly one bit, 239. With expressions evaluated
(and const_def's optional increment honoured), the whole
file reproduces every anchor (441, 1663 EVENT_67F, 1703
Giovanni) AND the empirical 239. Tower ids: rival 239;
3F 241/242/243; 4F 249/250/251; 5F 258-261; purified zone
263; 6F 265/266/267; Marowak 271; 7F Rockets 273/274/275;
rescued-2 279; flute 296; rescued 1231 (the Fuji pair is
split across the file - _2 sits in the Tower block, the
main flag 900 lines later). NUM_EVENTS is $A00, so the
flag array is 320 bytes; bits past it in a wide diff are
toggleable-object flags (the rival hiding, etc.), not
events.

The fights, briefly. Rival (trigger (14,6)/(15,5); Rival2
#4: Pidgeotto 25 / Growlithe 23 / Exeggcute 22 / Kadabra
20 / Wartortle 25) paid Y1,625 and cut Blastoise to 87/139.
The Channelers are the leg's real cost - thirteen of them,
all single/double Gastly 22-24 or Haunter 22-23 - and
their Night Shade / status attrition ground Blastoise from
87 to 16/142 across 3F/4F (levelling it to 44 on the way).
Sight lines do the scheduling: on 5F one talk-fight's
approach set two further trainer flags, and on 6F all
three flags fell in a single navigation sweep. The 5F
purified zone (cells (10-11, 8-9), heal on entry, resets
on leaving, reusable) is therefore used FIRST on arrival,
again before the 6F stairs - the probe's original
trainers-first order was revised mid-leg for exactly this.
On 7F the three Rockets (Zubat/Zubat/Golbat 25; Koffing/
Drowzee 26; Zubat/Rattata/Raticate/Zubat 23) dropped
Blastoise to 15/148 but never threatened a blackout.

Two traps documented for the next legs. (1) The ghost
MAROWAK's scripted battle reads as a WILD battle in RAM
(wIsInBattle == 1) - a flee-aware driver would run from
it, and running counts as not-defeated (the script shoves
the player right and re-arms the (10,16) trigger).
`beat_ghost_marowak` drives it with flee_wild off and
compares ball counts before/after (thrown balls are
dodged by script; none were thrown). Lv30 Marowak took
one Water Gun. (2) 6F's only southern corridor in the
world model runs through (6,8) - the Rare Candy ball's
cell. Item balls are objects, not tiles, so the grid
reads the cell open and `_walk_to` wedges on the ball;
taking the candy (bag-verified) clears the corridor. The
model has no notion of object-occupied cells; that is the
general gap.

Fuji: talking to him on 7F sets 1231 + 279 and his script
warps the player to MrFujisHouse, where Fuji (3,1) hands
over the POKE FLUTE (bag count 1, event 296). Exit south,
heal in Lavender.

Chain: probe149/flute.state - Lavender Town, party healed
(Blastoise Lv46, Arcanine Lv27, Diglett Lv22, NidoranM
Lv3, Voltorb Lv16 Flash, Oddish Lv23 Cut), money Y25,009,
bag: POKE FLUTE, SILPH SCOPE, LIFT KEY, RARE CANDY, HP Up,
TM02 + TM21 + TM24 (all unspent), 8 Poke Balls, 4 Great
Balls, 4 Super Potions, Fresh Water x1 (unspent). Dex 14.
Ports: `pokemon_tower` + `beat_tower_rival` +
`beat_ghost_marowak` + `rescue_mr_fuji` - and for once the
port is better than faithful: it was cold-replayed
end-to-end from probe148/scope.state in 345 s and reached
the identical end state (same money; Arcanine Lv28 rather
than 27 on battle RNG). Tests 101/101.
sha256 629b3a4f26cfacef8a9cc4bc5ca4126b9408a5ead2d99e150a2c3b57c97f58bd.
Save states stay out of git as ever; the chain head moves
to the Orin by hand with its sha256.

## 16. Saffron + Silph Co. (2026-11-07, probes 150/151): the bag cap, a two-lead grind, and the office that wasn't where the map said

Gates (probe150): the Route 8 guard takes the Fresh Water
(wStatusFlags1 bit 6). Mr. Psychic hands over TM29 (event
944). The journey rides strand ON gatehouse warp cells
without firing them - the crossing has to be walked by
hand, and the Route 8 gate's warp tile is the door's
BOTTOM cell (8,10); (8,9) is a dead floor tile at the
building front that eats a whole debugging cycle if you
trust the warp table over the game.

The Card Key (5F) taught the leg's first lesson: Gen 1's
bag holds 20 item STACKS, and the pickup silently fails
at the cap. The probe's bag was 20/20. Fix, as played:
Saffron Mart, sell the Nugget (+¥5,000) and the Antidote
stack (+¥200) - shop menus are stage-gated on menuY
signatures (1 = BUY/SELL/QUIT, 4 = the list) and the
money delta is the only trustworthy receipt. Then the
key room via the (9,15) pad bounce to 9F and back.

The rival (7F west room, trigger (3,2)/(3,3), event
1856; Pidgeot 37 / Growlithe 38 / Exeggcute 35 /
Alakazam 35 / Blastoise 40) stopped the first pass
cold: two losses from Blastoise ~103/155 starts - the
typed driver plays correctly, it just loses - and an
in-battle potion-support wrapper wedged silently once
(the field menu or nothing, ever since). Vlad chose
the grind over the item-policy build and over skipping
ahead.

The grind (probe151): lead-and-solo, because Gen 1
switch-training pays nothing to a fainted participant
and splits XP - the grinder leads every fight it takes
XP from. Blastoise 48 -> 52 on Silph's own trainers
(finite, best XP + money density, and the 9F nurse is a
free in-building heal); Arcanine 27 -> 38 was the real
deficit and outgrew the building: 4F + 11F east, then
the Lavender-side route pools - Route 8, Route 10,
Route 12 (gate corridor crossed on foot; the Snorlax
at (10,62) woken with the Poke Flute from the bag menu
and beaten with no ball thrown), Route 13, and two
Route 14 fights to close the last 2,639 XP. Lessons
that cost real time: a whiteout is invisible to an
all-zero-HP check (Gen 1 auto-heals at the respawn -
detect it by the money/map signature after every
battle); the executor's planner stalls on ~85-cell
walks and on NPC bodies in chokepoints (the Route 12
pier is a waypoint chain; Fisher4's beaten body seals
his 1-wide dock cell; the (5,49) shelf is the detour);
Route 12 <-> 13 is a SOUTH map connection (offset
-20), Route 13 <-> 14 a WEST one at row 10, and the
block grid lies about half-block dock tiles. Route 12's
Fisher5 (ev1160) sits in a tile-sealed west-shore
pocket - one-way ledge in, no walk-out, Dig is
cave-only in Gen 1 - and is skipped by design; Route 6
and Route 11 were never needed. Grind totals: no
whiteouts after the detector was added (one before it,
in a discarded lineage), money ¥37,484 -> ¥81,570.

Third rival attempt: from the nurse at 100%, far-side
circuit, nobody chipped, no top-off spent. Blastoise
Lv52 soloed the team and fainted on the ace (+5,181
XP); Arcanine Lv38 closed it at 81/130. Event 1856.

Lapras: the 7F worker's gift routes to the box (party
full; nobody deposited or released). GivePokemon stops
at the NICKNAME screen, which is not a dialog state -
dialog closers wedge on it and the player reads as
glued to (2,5). START confirms an empty name; then
BIT_GOT_LAPRAS sets. Verified three ways: the status
bit, dex 14 -> 15, Lapras in the box.

Giovanni (event 1935): the compiled office geography
was wrong and the block grid nearly kept it wrong -
the 11F middle room (Giovanni (6,9), President (7,5))
is entered ONLY through the (6,12) card-key door from
the SW room, via the (5,7) pad chain and the west
column; the east column / south corridor route
dead-ends against it. Rocket1 (3,16, ev1924) guards
the SW room and is fought on sight. Blastoise took
8 HP across both fights and levelled to 53. The
President's only stance is (6,5), reached from (5,5) -
a dummy "inaccessible" warp tile that can be stood on,
which the executor's planner treats as a terminal, so
the office is walked by hand in both directions. The
Master Ball (event 1933, bag count 1) lands as the
bag's 20th stack - the cap the leg started with.

Chain: probe151/silph.state - Saffron City, healed
(Blastoise Lv53, Arcanine Lv38, Diglett Lv22, NidoranM
Lv3, Voltorb Lv16 Flash, Oddish Lv23 Cut), money
¥89,189, bag 20 stacks incl. CARD KEY and MASTER BALL,
Lapras Lv15 in the box, dex 15.
sha256 6b33101c55c8ee2251b34ca09ab1cb4ad04a2d35e2bde280e504bba71067ca28.
Ports: `saffron_gates` + `silph_co` with separable
beats (`silph_card_key`, `silph_grind`, `silph_rival`,
`silph_lapras`, `silph_giovanni`, `silph_master_ball`)
and the general machinery - `_silph_dfs` (the
model-free navigator that generalises the explore_nav
story for FACILITY interiors), `_silph_cab_to` /
`_silph_elevator`, the Mart sale, the gate/pier/border
crossings. NOT cold-replayed end-to-end, unlike the
Tower port: the grind alone ran ~2h of wall time
across a dozen probe scripts with hand-built
crossings, so the port is a faithful transcription
and the probes' saved intermediates are the proof
chain. Tests 104/104.

## 17. Saffron Gym / Sabrina (2026-11-08, probe152): the bag cap again, a learned warp graph, and the settle that lied

Bag first, again: Sabrina's post-battle script awards
TM46 only if the bag has room - and the Silph leg had
ended at exactly 20 stacks. This time the fix was PC
item storage, not a sale: the LIFT KEY (dead weight
since the Hideout) went into Bill's PC at Saffron
(wNumBoxItems $D53A). The storage menu shares its
signature with the PC main menu (topY 2, max item 3);
it is told apart by the cursor resetting to 0 when the
"Accessed Item Storage System." text clears - and A
presses must stop the instant it does, or the next one
selects WITHDRAW. Verified in RAM both directions:
bag 20 -> 19, storage [Potion, Lift Key].

Saffron City defeats the stock rides: journey() returns
None for Pokecenter<->Gym and the executor spins. The
probe crossed the city on the tile grid with
RAM-verified single steps, and the Pokecenter door has
its own gremlin - a wandering girl NPC parks on the
door stance (9,30); entry is an NPC shuffle from
(10,31). Inside, heal_at_pokecenter works unchanged.

The gym is one map (178), a 3x3 of rooms joined by 30
warp pads = 15 reciprocal pairs. The graph was learned
empirically (243 cells, 946 edges) and the compiled
table from SaffronGym.asm's warp events agrees with
all 38 teleports the learner recorded - the table now
lives in run_real as SAFFRON_GYM_PADS and the port
plans over it directly.

Two exploration bugs worth keeping. First, the settle:
a sight trainer's walk-up runs under wJoyIgnore with
no battle and no dialog yet, so a settle that breaks
on the first quiet check races the fade and records
the step as a WALL. Channeler1 "didn't exist" for a
whole pass that way; her sight column (10,3) was
reachable all along. The strong settle - three
consecutive quiet checks, joy-ignore clear - is now
the gym standard. Second, explore()'s frontier
fallback: when navigation to a frontier cell fails,
it marks ALL that cell's untried directions as walls,
poisoning cells it never tested. Purge rule: delete
None edges whose target was never actually visited.

The sweep (all seven trainers, events 866-872, sight
range 3 facing down; teams in the port's table): the
first pass fainted Blastoise to Psychic1's party and
cost the only Super Potion; Channeler1, found late,
dropped it to 31/178 again. Two heal trips. Sabrina
herself (Kadabra 38 / Mr. Mime 37 / Venomoth 38 /
Alakazam 43, the $FF custom-moves entry) fell to a
Lv55 Blastoise solo: 51/178 left, Hydro Pump dry,
Water Gun 25->17. Marsh Badge, TM46 in the freed bag
slot, money JPY 97,956. Chain head
probe152/sabrina.state.

Port (beat_sabrina + deposit_item + _gym_navigate +
_saffron_grid_walk): COLD-REPLAYED end-to-end from
silph.state on the third attempt. Attempts one and
two failed informatively - a mid-sweep blackout the
recovery-less sweep could not absorb, then a Sabrina
blackout stalling the scene ride in the respawn map -
and the port now carries the brief's own contingency
as code: heal-and-re-enter recovery inside the sweep,
and one Sabrina re-attempt after a blackout. The
replay's path cost more than the probe's (money
halved by blackouts; Oddish took XP and an
Acid-for-Sleep-Powder swap from a level-up prompt);
the chain head remains the probe's state. Tests
108/108.

## 18. Fighting Dojo (2026-11-08, probe153): the King's flag range, a frozen Pokédex page, and a species gate

The mini-leg Vlad unlocked by making the dojo's one
permanent decision himself: Hitmonlee over Hitmonchan.
The case, as presented to him with Gen 1 numbers: Lee
runs everything off Attack 120 / Speed 87 (Double Kick
now, Hi Jump Kick later, and Gen 1's crash-on-miss
penalty is a token 1 HP); Chan's famous elemental
punches are Special-based in this generation and run
off its 65 Special, not its 105 Attack - the coverage
is a trap, and what remains is a slower, sturdier
fighter. He picked the kicker.

The dojo (map 177, 10x12; Saffron door warp (26, 3),
entered from (26, 4) on the Sabrina leg's grid walk)
is one open mat. Its script holds a trap for the
unwary verifier: the Karate King's post-battle script
runs SetEventRange(EVENT_BEAT_KARATE_MASTER ..
EVENT_BEAT_FIGHTING_DOJO_TRAINER_3), so beating him
first would light all four Black Belt flags unread.
The belts were fought first and flagged individually
(850-853, parser re-validated on every anchor -
37/239/441/864/865/1231/1663/1703 - before 848-855
were trusted). In the event, the room did the ordering
itself: entering from the (4, 11) mat, the straight
walk north up column x=4 toward BB1's sight cell
crossed BB4's row 7, BB2's row 6 and BB3's row 5
sight lines first, and each belt engaged and fell on
its own row - Mankey/Mankey/Primeape 31, Machop/
Machoke 32, Primeape 36, Machop/Mankey/Primeape 31,
payouts totalling JPY 3,250, Blastoise levelling
55 -> 56 mid-column. The King is not a trainer-header
entry: the map's default script engages him when the
player stands on (4, 3), left of his (5, 3), and the
trigger fired first try (his Hitmonlee 37 +
Hitmonchan 37 - the player previews both gifts in
his party - paid JPY 925 and set 849). Across all
five fights Blastoise took zero damage: a clean OHKO
sweep, no items used (the bag's Super Potion count
was already 0 after the Sabrina sweep, so
_maintain_party never even fired).

The pick. Lee's ball is the west ball at (4, 1),
Chan's the east at (5, 1) - but the port does not
trust the cell. The ball's text runs DisplayPokedex
before its Yes/No, and DisplayPokedex leaves the
species in wCurPartySpecies ($CF91, from the ROM's
own sym file): the probe read 0x2B (Hitmonlee) from
RAM, with the dex page itself on screenshot -
"HITMONLEE, No. 106, KICKING" - before any
confirmation was pressed. The first ride then failed
instructively: the dex page waits on
WaitForTextScrollButtonPress, and the Lapras ride
(START presses + close_dialog) never dismissed it,
because close_dialog only presses while in_dialog
and the dex screen is not a dialog state - the
before/after screenshots were byte-identical, a
frozen page. Raw A presses dismiss it (probe153e);
from there the established pattern held (A confirms
YES at the take prompt, interleaved START clears
GivePokemon's nickname screen with the default
name). Verified three ways from RAM, as with
Lapras: EVENT_GOT_HITMONLEE (854) and
EVENT_DEFEATED_FIGHTING_DOJO (848) set,
EVENT_GOT_HITMONCHAN (855) clear, owned dex
15 -> 16, species 0x2B physically in the box (Lee,
Lapras, and the five catching-detour species),
party list unchanged - and a fourth, visual check:
the room screenshot shows (4, 1) empty and Chan's
ball still sitting at (5, 1), untouched. The other
ball's text would now only say "better not get
greedy"; it was never talked to.

Chain head probe153/dojo.state - Saffron City at
(26, 4), outside the dojo door: money JPY 102,131
(97,956 + 3,250 + 925, arithmetic exact), party at
full HP (Blastoise Lv56; no heal stop was needed),
bag unchanged at 19 stacks, Lift Key still filed in
PC item storage next to its Potion.

Port (fighting_dojo(choice="hitmonlee") +
take_hitmon / take_hitmonlee + _dojo_walk /
_dojo_ride_scene / _dojo_fight / dojo entry-exit):
the choice is a parameter with this line's value,
and take_hitmon carries the species gate as code -
it returns False without touching the Yes/No if
wCurPartySpecies is not the chosen species, and
refuses outright if the other gift's flag is set.
The brief's blackout contingency (heal, re-enter,
resume once) is in the umbrella, unused. COLD
REPLAY from probe152/sabrina.state passed on the
first attempt: fighting_dojo returned True and the
end state matches the probe chain on every invariant
- same money to the yen, dex 16, same flags, same
box, same party, same (26, 4) doorstep. The single
difference is Blastoise's HP, 151/181 against the
probe's untouched 181/181: battle RNG, not path
divergence. Tests 112/112 (four new dojo-constant
tests: event ids, species/gate addresses, the gift
table's west/east geometry, the belt table).

Gap notes: the dojo is a rare interior where the
stock world grid plus a column walk suffices - no
learned graph, no DFS (contrast Silph's components
and the gym's pads). The reusable artefact is the
gate, not the geography: any scripted object that
previews its gift through DisplayPokedex - the
fossils, the other Hitmon, any future one-of-two -
can be identified from wCurPartySpecies before the
player commits, and that check now exists as a
pattern. What the world model still lacks is any
representation of a one-of-two choice as a state
edge; the dojo's two balls are, to the planner, two
identical item pickups, and only the port's
parameter knows one of them ends the other.

## 19. Fuchsia leg (2026-11-09, probe154): a one-way gate, a zoo with a step budget, and the party screen that ate a battle driver

Bag prep first, and it bit. The leg adds HM03, HM04, the
Gold Teeth and TM06 to a 19-stack bag (cap 20), so three
spare TMs - TM02, TM21, TM34 - went into Saffron PC item
storage beside the Potion and the Lift Key. The §17
deposit's menu signature (MAX==3, topY!=0) turned out to
be stale-byte fragile in lineages that had already used
a PC: the bytes linger from the last session, the check
passes while the screen still shows "VLAD turned on
the PC.", and the steering misses. One intermediate
probe routine with a neighbouring wrong predicate
(withdraw demands the dialog flag down; the storage
menu keeps it up) pressed A in the live storage menu
and WITHDREW the Potion and the Lift Key into the bag.
Both incidents were caught by RAM verification in the
same phase and fully repaired there: the working
predicates are main menu = MAX==3 AND topY==2 AND not
in dialog, storage = the cursor reset 1->0 observed
BEFORE pressing A. End state verified stack-by-stack:
bag 19 -> 16, storage exactly {Potion, Lift Key, TM34,
TM21, TM02}, TM24/TM29/TM46 kept in the bag.
deposit_item in run_real.py now carries the fix.

The road south was quiet except for its doors. Gate
warp cells are DIRECTIONAL - they fire only when
stepped onto heading INTO the building. Route 8's
gatehouse strands every stock ride on the door's top
cell (1, 9), sliding along the front; the crossing is
a stance at (0, 10) and a step EAST onto the door
(the mirror image of §16's westbound crossing, which
worked for the same reason). Route 12's Fisher5
(event 1160) was guarded at every checkpoint and
never engaged; the pier followed §16's waypoints.
Standing trainers on Routes 14/15 and a few wilds
paid JPY 1,925 and a Blastoise level (56 -> 57) on the
way in. One honesty note on the guard: a fresh
const-parse of event_constants.asm puts Fisher5 at
692, and flags 686-692 (all seven R12 trainers) read
False in the final chain even though §16 records most
of them beaten in the grind. The 1160 anchor is the
numbering the codebase itself uses and has validated
behaviourally across §16/§17; the discrepancy is
recorded here rather than resolved - fresh parses
have been wrong before (§15's expression trap), and
the guard that matters (never enter his pocket) held
under either numbering, since the route never goes
there.

The Safari Zone broke the world model twice. Its
walkable() follows per-tile gfx data and splits
Center into disconnected pieces; Gen 1's real rule
(CheckTilePassable) tests ONE tile - the destination
cell's BOTTOM-LEFT tile - against the tileset's
passable list, plus tile-PAIR collisions on top.
Even with correct grids, Center's west doors open
only into its own sealed NW component: the route to
the West area rings the whole zone, Center -> East ->
North -> West (~430 steps of the 500 budget in
practice). The step counter wSafariSteps (0xD70D) is
stored BIG-ENDIAN - 0x01F4 at entry, gate-interior
steps not counted - and the balls live at 0xDA47.
One entry, JPY 500: paid at the counter from (4, 2)
facing right (Gen 1 counter-talk), ring walked with
a replanning BFS over grids compiled from pokered's
.blk data, Gold Teeth lifted at West (19, 7), HM03
SURF from the Secret House guru at West (3, 3) - his
event flag (2176) sets at the END of the script, so
the text is ridden fully before the flag is read.
Six encounters, all RUN from through the Safari
menu, balls 30 throughout: Doduo 26, Exeggcute 23,
NidoranM 22, Paras 23, Nidorino 30, Venomoth 32 -
nothing caught (the catching decision is Vlad's; the
zone re-enters for JPY 500). Exit was a deliberate
burn of the last 37 steps to ejection - items kept,
auto-returned to the gate. The Warden's exchange
verified both ways in RAM: teeth 1 -> 0, HM04
STRENGTH in the bag, events 569/568 set. Neither HM
was taught to anyone.

Fuchsia Gym's invisible walls are honest collision
tiles and the model grid sees them fine; the gym's
real traps were social and mechanical. Engagement:
stepping into a stance can start a sight trainer's
walk-up, and a DIRECTION press during it aborts the
engagement - ride it pressing only A; and a talk's
first A must be pressed blind, because waiting for
the dialog before pressing A never opens it (the
press IS the talk). The stock battle driver then
wedged twice on phases this gym serves constantly:
the shift prompt's party screen with a text box open
("... is already out!") - its stale-signature branch
mashes A, which re-selects the active mon and loops
forever - and move rejection (a Disable'd Hydro
Pump), same A-mashing shape. The fix is a hardened
loop: the party screen gets unconditional B priority
(B backs out whether or not a text box is up; after
a dozen B's it really switches), and the move pick
rotates when a confirmation spends no PP. With it,
the six trainers (events 602-607, object order
confirmed by three flags before the rest were
trusted) fell in seconds each. Koga (Koffing 37 /
Muk 39 / Koffing 37 / Weezing 43): Blastoise walled
the first three; the Weezing's Selfdestruct fainted
Blastoise from full line duty AND itself - as Koga's
last mon the double KO still pays: Soul Badge (6
badge bits), event 601, TM06 Toxic into the freed
bag slot (event 600), all verified from RAM. Two
mid-gym heal trips; heal_at_pokecenter FAILS in
Fuchsia (its counter logic never completes there) -
the port heals by riding in and talking to the nurse
directly.

Chain head probe154/fuchsia.state, sha256
6e30c19239abf2012ce88716f43251df145e75d1dceea2b2e
ec2a297b250c669a - Fuchsia Pokecenter, party at full
HP: Blastoise Lv58, Arcanine Lv39, Diglett Lv22,
NidoranM Lv3, Voltorb Lv16 (Flash), Oddish Lv23
(Cut); money JPY 115,288; dex 16; bag 19 stacks
incl. HM03 + HM04 + TM06; box unchanged (Lapras,
Hitmonlee + 5); PC storage: Potion, Lift Key, TM02,
TM21, TM34. No blackouts all leg.

Port (fuchsia_road + safari_zone_hms +
give_teeth_get_strength + beat_koga): the Safari
engine is the reusable core - SAFARI_GRIDS (grids
compiled from pokered .blk under the bottom-left
rule, embedded as bitsets), _safari_plan/_sz_nav
(ring routing over the areas + world-model warp
graph), _safari_steps (big-endian), _safari_run_
battle (RUN-only; catching stays a policy, not a
default), ejection as a legitimate exit when the
budget won't cover the ring back. _drive_battle_
hardened carries the party-screen B priority and
the PP-stall rotation. deposit_item's PC-menu
predicate is fixed. COLD REPLAY passed: fuchsia_
road, safari_zone_hms and give_teeth_get_strength
replayed uninterrupted from probe153/dojo.state with
probe-identical money at every checkpoint (JPY
104,056 / 103,556; the replay's five RUN-from
encounters were Exeggcute 27, Paras 23, Nidorino 30,
Chansey 26, Nidorina 30). beat_koga failed its first
two replay attempts - a sight-engage dialog starving
_step_to of A presses, then a beaten trainer's
walked-up sprite blocking the planned cell invisibly
to the tile grid - and the port now carries both
fixes (dialog-aware stepping, learned sprite blocks)
plus the probe's heal trips as umbrella recovery
(_fuchsia_gym_heal_trip, lead under 40% or fainted);
with them, beat_koga replayed from the same run's
Warden state to an end state identical on every
invariant: JPY 115,288, the same party at the same
levels, Soul Badge, TM06. Tests 121/121
(nine new: BE step counter, ball counter, grid
dimensions and stood-on cells, ring-route plans over
the real grids + pokered warp tables, ball cells
never routed through, Fuchsia item/event constants).

Gap notes: the bottom-left-tile rule is the general
FOREST-tileset truth - the world model's walkable()
is wrong for every forest map, not just the Safari
Zone (Viridian Forest included), and pair collisions
still have to be learned by stepping. The Safari
Zone remains a one-visit place in the port: the
engine enters, routes and leaves, but a catching
expedition needs a throw/bait/rock policy and a
target list, both Vlad's to set. The event-id
numbering split (codebase evparse vs a fresh const
parse, Fisher5 1160 vs 692) wants a diffing session
against wEventFlags on a known state before any
future leg trusts a fresh parse for a NEW flag.

## 20. Lapras Surf + Safari rare hunt (2026-11-09, probe155): the HM a star cannot learn, one-way geography, and the zoo again

Job A was Vlad's call over the lean presented to him:
Surf goes to the boxed Lapras, not over Blastoise's
Bubble. At the Fuchsia PC, TM24/TM29/TM46 were deposited
first (the bag sat at 19 stacks and the hunt prep needed
room for two rods), then NidoranM (Lv3) was deposited
and Lapras Lv15 withdrawn. Lapras knew Water Gun and
Growl - two moves - so per pokered's LearnMove the HM03
teach could only fill the first empty slot: the
forget-flow runs solely at four full slots, and the port
asserts exactly that (the ONLY legal change is the move
appended in the first free slot). Verified from RAM:
Lapras [Water Gun, Growl, SURF], in the party at slot 5,
Blastoise's four move bytes byte-identical (Hydro Pump /
Tail Whip / Bubble / Water Gun). The port is
teach_hm_to_boxed over _pc_swap_with_heal - stock
pc_swap ends in heal_at_pokecenter, which §19 proved
fails in Fuchsia - and its cold replay from
probe154/fuchsia.state reproduced the probe's end state
exactly (party, money, bag, box all compared
field-by-field).

Job C died on a ROM fact. Vlad's follow-up decision -
teach HM04 Strength to Arcanine replacing Roar - is
engine-impossible: Arcanine's tmhm bitfield in
data/pokemon/base_stats/arcanine.asm (the very data
CanLearnTM reads) contains no HMs at all, and neither
does Growlithe's. Verified three ways: the bitfield
itself, a behavioural teach attempt with the identical
flow that had just taught Lapras (Arcanine's moves came
back unchanged), and the HM04 teach-flow frames. The
coordinator declined the fallback of writing Strength
into Arcanine's struct: Vlad had authorised a struct
edit only to REMOVE Roar after a legitimate teach, and
adding a move the engine would never produce is a
brighter legitimacy line - it would taint a save line
whose ports and cold replays are all engine-verified.
Arcanine stays Bite/Roar/Ember. The verified
alternatives are Vlad's to pick: Lapras can learn
Strength into its free fourth slot right now (making
it the two-HM carrier: Water Gun/Growl/Surf/Strength);
the boxed Hitmonlee can learn it; Blastoise can, at
the price of a replacement decision he already
declined once. Until he chooses, Strength is on
nobody: Surf alone reaches Cinnabar, but the Seafoam
crossing wants both.

Job B's rods ran into geography. The Good Rod is a free
gift in Fuchsia (Guru's brother, map 164) and was
collected and bag-verified - and it cannot produce
Dratini anywhere (its only group is Goldeen/Poliwag
Lv10). Dratini needs the Super Rod (the four Safari
areas share its group: Dratini/Krabby/Psyduck/Slowpoke
Lv15, 12.5% per cast). The brief's detour - hop rides
Fuchsia -> R15 -> R14 -> R13 -> R12 house - is one-way-
locked in reverse, engine-verified: that road is a
one-way descent from Lavender. Route 13's plateau and
its pier strip are separate components joined only by
ledge jumps downward; Route 14's north strip is the
same trap; the world model's and even the compiled
engine-rule grids agree there is no eastbound path, the
executor's own tile_path concurs, and the one live
_executor ride spun replanning against the ledges. There
is no Bicycle in the bag for Cycling Road, and the only
feasible route (Surf R19/R21 to Pallet, Diglett's Cave,
R11, the R12 gate, the pier) needs Surf-step machinery
the executor does not have - water maps are capability-
gated in the world model but no surf step exists in the
executor. Making that trip is a scope decision for
Vlad, so Dratini was left unfished and the four entries
went to grass. Fisher5 was never engaged; nothing went
near Route 16's Snorlax.

The hunt itself (four entries, Y500 each, money
115,288 -> 113,288; dex 16 -> 22). Encounter data was
compiled from pokered (grass slot 8 = 4.3%, slot 9 =
1.2%): East holds Kangaskhan (s8) and Scyther (s9),
North Chansey (s8) and Tauros (s9), West Tauros (s8)
and Kangaskhan (s9), Center Scyther (s8) and Chansey
(s9). Species were read by INTERNAL id; a naive parse
of pokemon_constants.asm that ignores const_skip shifts
every later id (it produced Chansey 0x26, Dratini 0x48,
a "Tauros" that is Diglett) - the const_skip-aware
parse validates against all 16 species constants this
codebase already carried and against §19's raw Chansey
sighting byte 0x28. The Safari battle menu's cursor
bytes were measured live: left column 1, right column
13, no wrap (BALL=(0,1), BAIT=(0,13), ROCK=(1,1),
RUN=(1,13)) - _run_away's stale 15 is never reached,
which is harmless for RUN but wrong for aimed picks.

Entries: E1 East - PARAS 22, DODUO 26, EXEGGCUTE 25,
NIDORINO 33 caught; Kangaskhan twice fled. E2 North -
RHYHORN 26 caught; Tauros 28 seen and fled. E3 East
again (West proved unreachable: Center's fence-maze gap
is mis-modelled in SAFARI_GRIDS and the world model
alike, and _sz_nav's warp-cell dance dies at North
(38,12) on the ring) - KANGASKHAN 25 caught on its
fifth encounter of the entry. E4 North - no catches;
Tauros twice more, a Chansey in an earlier transit,
Scyther once in a discarded crash run. All catches
filed in the BOX (party full; SendNewMonToBox files
with no nickname prompt) and verified from RAM: dex
count, box contents, species. Final box additions:
Paras, Doduo, Exeggcute, Nidorino, Rhyhorn, Kangaskhan.

Two hunt mechanics notes. First, the exit: when the
step counter hits zero the PA announcement is a dialog,
and an unridden dialog freezes the player solid -
entry 1's first burn loop pressed directions for 600
iterations against an open text box. The hunt settle
rides dialogs (close_dialog) as well as battles; the
rescue from the mid-entry checkpoint (saved after
every catch - the other lesson: a dead process loses
its log, so battle records now print as they complete)
ejected cleanly. Second, bait: the compiled formula
(engine/battle/core.asm - after each action, flee iff
a random byte < speed*2, /4 while the bait factor at
0xCCE9 is up, *2 while the escape factor at 0xCCE8 is
up; bait halves the catch rate, rock doubles it) says
bait-first is right for the rares. The live hunt
disagreed in pattern if not in law: every baited
target fled after exactly one ball (10 of 11
encounters) and all six catches were unbaited
first-ball throws. The formula is engine-true and the
factor byte was read live, so the pattern is recorded
as an open question - bait-duration rolls and the
deterministic input cadence correlating the RNG are
the candidate causes - not as a mechanics claim. A
future hunt should A/B it deliberately.

Port: teach_hm_to_boxed, _pc_swap_with_heal,
_teach_hm_free_slot (strict free-slot assertion),
get_good_rod, safari_rare_hunt with _safari_hunt_entry
(stock-settle transits - the hunt settle breaks
_sz_nav's warp dance; pacing hunts), _safari_hunt_battle
(bait/ball policy above), _safari_menu_pick,
_safari_grass_pair over the compiled SAFARI_GRASS
bitsets, and the target/catch/speed tables. Fidelity:
Job A cold-replayed exactly; the hunt port is a
faithful procedure (Safari RNG does not reproduce
catches). No Job C code exists, deliberately. Tests
128/128 (7 new). Chain head probe155/safari-hunt.state:
Fuchsia PC, party healed, Lapras aboard with Surf,
dex 22, money Y113,288. Open for Vlad: the Strength
carrier, the Super Rod trip (and with it Dratini), and
Route 16's Snorlax.

## 21. Lapras Strength (2026-11-10, probe156): verification first, and the five-minute leg

The smallest leg of the run, run under the rule the
previous one bought: verify before you offer, and
verify again before you teach. Vlad's re-decision
(2026-11-10) put HM04 on Lapras - Strength into the
free 4th slot, no replacement, after the Arcanine
pick proved engine-impossible in S20.

Both pre-checks passed before a single input was
pressed. First, the ROM data: Lapras's tmhm learnset
in pokered's data/pokemon/base_stats/lapras.asm - the
very bitfield CanLearnTM reads - lists SURF and
STRENGTH. Second, the live save: a fresh RAM read of
probe155/safari-hunt.state showed Lapras in party
slot 6 holding exactly [Water Gun, Growl, Surf,
empty], Blastoise at [Hydro Pump, Tail Whip, Bubble,
Water Gun] and Arcanine at [Bite, Roar, Ember].

The teach itself was the bag flow behind
_teach_hm_free_slot, held to the same strict-append
assertion: the only legal change is Strength landing
in the first empty slot. It did - Lapras now runs
[Water Gun, Growl, Surf, Strength] with Strength at
its full 15 PP. Everything else is byte-identical to
the start state: both other movesets, the party
order, money Y113,288, the 17-stack bag (HM04 still
x1 - an HM is never consumed), dex 22, the box.

Media (probe156/media): the fast dialog ride's frame
burst froze on the bag list - at headless cadence the
screenshots lag the text - so the teach was re-driven
slowly on a scratch copy to catch the text frames.
The catch was worth it: alongside "Booted up an HM!",
the party ABLE screen shows Blastoise and Lapras ABLE
and Arcanine NOT ABLE - the S20 incompatibility
finding rendered in the game's own UI - over the
words "LAPRAS learned STRENGTH!".

Port: teach_strength in run_real.py - the pupil is
located by the Surf it already carries, its live
moveset is read before any input, a four-move or
Surf-less pupil stops the step untouched, and the
teach runs through _teach_hm_free_slot. Cold replay
from safari-hunt.state through the port alone ended
field-identical to the probe's chain head (party,
money, bag, box, dex all compared). Tests 131/131
(3 new: TestTeachStrength parses both learnsets out
of pokered - Lapras holds SURF + STRENGTH, Arcanine
holds no HMs - so the S20 finding is now a regression
test, not just a story). Chain head
probe156/lapras-strength.state: Fuchsia PC, party
healed, Lapras the two-HM carrier (Surf + Strength),
dex 22, money Y113,288. Cinnabar needs only Surf;
the Seafoam crossing wants both, and now has both.
Still Vlad's calls: the Super Rod trip (and Dratini),
Route 16's Snorlax, the TM shelf, Rare Candy / HP Up.

## 22. The Grand Tour (2026-11-10, probe157): surf machinery built and proven - and Route 20 is sealed

Vlad's chosen route: surf around Seafoam to Cinnabar (Blaine),
on to Pallet and the Super Rod, home to Fuchsia, then fish
Dratini in the Safari Zone. Phase 0 landed in full. The
crossing did not - because the geography the route assumes
does not exist in Gen 1. This section records both halves,
and the tour is PARKED on Vlad's call at the Seafoam shore.

SURF MACHINERY (built, live-proven). Engine facts compiled
from pokered: there is NO A-button water prompt in Gen 1;
boarding is the party-menu SURF field move. The tile in
front must pass IsNextTileShoreOrWater (sampled tile
$14/$32/$48); the engine steps the player onto the water
itself and sets wWalkBikeSurfState (0xD700) to 2. While
surfing, stepping onto a land-passable cell auto-disembarks;
onto $14/$48 (and $32 off SHIP_PORT) you keep surfing.
Build: the generator now emits the sampled `tiles` and the
tileset passable list (`coll`) for ALL 247 maps (every
pre-existing field byte-identical, verified by field-diff);
world.py gains GameMap.surf_cells, GameMap.tile_walkable
(engine-true passability from tiles x coll - the walk grid
cannot be trusted where it is the open-grid coherence
fallback: Route 20, Pokemon Mansion 3F, Rocket Hideout B4F,
SS Anne 1F Rooms, Celadon Mansion Roof, Lance's Room),
World.surf_path (land U surf BFS: warp-destination rule,
ledge hops, TilePairCollisionsWater pairs) and
World.surf_crossings (journey()'s arrival arithmetic);
pyboy_emu gains field_surf (the _field_move macro);
run_real gains the surf core (surfing / _surf_carrier /
_surf_board / _surf_step / _surf_walk_to / surf_to):
one RAM-verified step at a time, wilds fled, trainers
fought, capability gated on the live party read (Lapras).

Two live traps banked. (1) TRAINER SIGHT-LOCK: a step can
be refused in all four directions with no battle - the
trainer has spotted the player and the engagement script
stalls while directions keep being pressed; _refusal_recover
idles with neutral input, taps A, and resolves the battle
that fires (R19's Swimmer4, whose LIVE sprite sits at
(9, 13), two tiles south of his .asm object coords - a
tall-map sprite-loading offset). (2) A fled battle can
leave its empty text box standing, swallowing every later
direction press; the steppers drain it (close_dialog).

PROOF HOP (probe157a; re-run byte-identical): Fuchsia PC ->
out -> Route 19 via the ledge staircase -> beach stance
(9, 9) -> BOARD (surf byte 2, standing on (9, 10)) -> swim
to (9, 16) -> disembark (byte 0, on foot at (9, 9)).
Swimmer4 beaten on the walk back (+150 yen). R19->R20
crossing also proven (landed surfing at R20 (95, 4)-ish;
the held crossing press carries a few tiles into the new
map - surf_to verifies the map, not the arrival cell).

THE BLOCKER: ROUTE 20 HAS NO SURFACE PASSAGE PAST SEAFOAM.
With engine-true passability, the island (x43-62), $3A
shoal columns at x43/x55/x62, the row-1 $3A band (the row-0
"all-water northern channel" is a sealed border strip) and
the southern strip split at x62 cut Route 20 into two
basins that share NO cell:
- East basin (from R19): the island's north shore, the west
  cave's yard, the x44-45 channel, the west pool - a closed
  system, reachable and fully navigable, going nowhere west.
- West basin (from Cinnabar): the southern strip (rows
  14-16) and the lagoon's east pool (x56-61, rows 12-16).
Verified three ways: tile data + BFS region computation;
unit tests (test_route20_has_no_surface_passage_past_seafoam);
LIVE - a westward press at (63, 14) bumps and
wTileInFrontOfPlayer reads $3A. (One live read briefly
suggested $14 there; it was a stale facing byte, one step
behind - re-measured under a settled face.) The $11 plateau
patches are decorative mesas ($11 is not in Overworld_Coll)
- not standable; both cave entrances sit in ledge bands and
are reached from their own yards. No ledge hop bridges the
basins (every face's back cell is unstandable mesa), there
are no Strength objects on the surface, and the land detour
is closed too (the Fuchsia->Lavender road is one-way-locked
northbound (S20), and Cycling Road needs the Bicycle we do
not have).

The only through-route is Seafoam's interior. A 1F-only
transit exists on the compiled grid: west door (4-5, 17) ->
west corridor -> the (6-7, 11) gap -> the central chamber
-> east rows 12-15 -> east door (26-27, 17). The two 1F
boulders are off that path; no Strength is needed; Articuno
is on B4F and untouched by it. The brief's fence - do not
enter the Seafoam cave system - was written for a surface
route that does not exist, so rather than improvise past
an explicit fence the tour parked: retreat to Fuchsia,
heal, save probe157/blocked-at-seafoam.state (sha256
4682fcdb62aabb80...; deltas vs the chain head: +150 yen,
Swimmer4's beaten flag). CHAIN HEAD UNCHANGED:
probe156/lapras-strength.state.

VLAD'S CALL: (a) authorise the 1F-only transit (the cave
lobby only - no B1F, no Articuno, no loot) and resume the
tour as planned; (b) authorise a fuller Seafoam crossing
if the 1F transit proves impassable live; (c) abandon the
Cinnabar route - noting Blaine, the Super Rod and Dratini
all hang off it (Pallet is unreachable any other way:
the R21 surf starts at Cinnabar, and the land roads are
one-way-locked or Bike-gated).

PORT STATE: the surf machinery, tile_walkable and the
generator's tiles/coll emission are in and tested
(142/142, 11 new). The tour functions - mansion_secret_key,
beat_blaine (quiz answers and gate events 680-685 compiled),
super_rod_run, safari_dratini (Super Rod group 6: Dratini /
Krabby / Psyduck / Slowpoke, all Lv15, Dratini 12.5% per
cast; unbaited-ball policy per the S20 anomaly) - are
written into run_real S22 from compiled pokered ground
truth (Mansion switch doors with ReplaceTileBlock b=Y,
c=X semantics and per-cell gate-block patterns) but are
UNPROVEN: the leg stopped before their first live step.
No cold replay past the block was possible; the
deterministic spans that did run (the proof hop) replay
byte-identical from lapras-strength.state. Media:
probe157/media (beach stance, first surf, disembarked).

## 23. The Grand Tour, completed (2026-11-10/11, probe158 + replay probe159): the fuller Seafoam crossing, three compiled "truths" that weren't, and the NPC the map cannot see

Vlad authorised the fuller Seafoam crossing ("go fuller
Seafoam crossing", 2026-11-10) and added the Vermilion
BIKE VOUCHER to the route mid-tour. The tour ran end to
end from probe156/lapras-strength.state with NO blackout
at any point. NEW CHAIN HEAD: probe158/grand-tour.state
(sha256 db0d713cb3c9cb84c7c7bdba15fe88d54d8688cf1bf08-
8ddae1c9df76df64f2f) - Fuchsia PC, healed, 7 badges,
Pokedex 26, money 136,251 yen, bag 20 stacks incl. BIKE
VOUCHER + SUPER ROD. Ported and pushed (9b5f53d, suite
151/151, 9 new pins) and cold-replayed in full (below).

SEAFOAM, FLOOR BY FLOOR. First, a correction owed to
S22: its "no surface passage" claim was OVERSTATED. The
island's north plateau IS a surface route - sail R20's
north channel, disembark at (61, 5), walk west to the
WEST door (48, 5). S22's BFS was surf-only and missed
the disembark-and-walk link; R20's two surf basins still
share no cell, the EAST door's yard is sealed from the
east (the $3A shoal column x62 rows 10-16 + row 17),
and a Fuchsia->Cinnabar crossing still needs the full
boulder cascade - but "Route 20's surface is sealed"
was wrong as stated. Cave entry is the west door ->
SF1 (4, 17); exiting a cave door lands on the cell in
FRONT of it (west door -> (48, 6), east door -> (58, 10))
and the exit pattern is: stand on the door cell, keep
pressing OUT until the map flips.

Boulder machinery (all RAM-verified): Strength via
Lapras's party-menu field move; the activation bit is
wSpriteStateData1 0xD728 bit 0, re-checked before every
push; a push takes TWO direction contacts (the first
only sets the tried-flag); boulder sprite k's cell =
wSpriteStateData2 0xC200+16k, (byte[+5]-4, byte[+4]-4);
hole cells are WALKER HAZARDS (surf_path treats them as
walkable floor) - SF1 {(17,6),(24,6)}, B1F {(18,6),
(23,6)}, B2F {(19,6),(22,6)}, B3F {(3,16),(6,16)} are
blocked in every cave leg. A hole push gets AT MOST TWO
contacts - a third could step the player onto the hole.
The cascade, in order (event flags are the verdicts):
1F boulder1 UP x4 from (18,11)..(18,8) to (18,6), LEFT
from (19,6) into hole (17,6) = event 1294; 1F boulder2
UP from (26,8), LEFT from (27,6), LEFT from (26,6) into
hole (24,6) = 1295. B1F boulder2 RIGHT from (21,6) into
(23,6) = 2497 (reached via SF1 (25,3)); B1F boulder1
RIGHT from (16,6) into (18,6) = 2496. B2F boulder1
RIGHT from (17,6) into (19,6) = 2504. B2F boulder2 is
the long way: B2F -> B1F -> B2F -> B3F peninsula ->
the current ride -> B4F lagoon -> up and around ->
LEFT from (24,6) into hole (22,6) = 2505 (SEAFOAM3:
the pool calms).

The currents are a one-way conveyor, not swimmable
water: pre-cascade there is NO free swimming in the
B3F pool. Boarding is pair-rule-gated by the SHORE
tile: the B3F peninsula (15, 7) is $15, the ONLY
boardable shore into the pool - $05 raised-floor shores
refuse ("No SURFing on LAPRAS here!", screenshot-
verified; the CAVERN pair {$14,$05} collides). Boarding
at the peninsula steps onto trigger (15, 8) and the
DefaultScript rides you to B4F (20, 15), surfing. B4F's
south door is ENTRY-ONLY pre-cascade (the DefaultScript
drift ejects you north - the prep notes had the
condition backwards; it fires when SEAFOAM3 is NOT
set). Post-cascade the finish is: B2F -> B3F -> B4F
(25,4) -> B3F (8,6) -> peninsula -> board -> CALM CHECK
(300 frames, still at (15,8)) -> surf east -> disembark
(23,9) -> climb out -> SF1 east pocket -> (26,17) door
-> R20 yard (58,10) -> surf to Cinnabar. ARTICUNO:
never engaged, never sighted (the B4F legs stay in the
lagoon and the north/east land, out of its island's
sight). No Seafoam catches; cave wilds fled, water
trainers fought by the walker. Cinnabar checkpoint
money 115,123 yen - the replay matched it to the yen.

MANSION. The S22 route was impossible as modelled, and
the reason is pure switch logic: the 1F stairs room's
two doors need OPPOSITE switch states in sequence
((12,6) open-when-OFF, then (10,8) open-when-ON) with
the only 1F statue west of both. The real route fell
out of an offline (map, cell, switch) graph search
that included the 3F hole drop: enter OFF -> (5,10) ->
2F -> (6,1) -> 3F -> statue ON -> hole (16,14) -> FALL
to the 1F strip at the same coords -> stairs (21,23)
-> B1F -> statue OFF -> statue ON -> key ball (5,13)
-> OFF -> ON -> exit (23,22) -> 1F east doors (26,27).
Two data corrections: B1F has TWO statues, (20,3)
stance (20,4) AND (18,25) stance (18,26) - the port
knew only the first; and hidden-event hole indices 1-2
on 3F land on 1F while index 3 lands on 2F (a miss is
recoverable by climbing back). The S22 YesNo guess is
SETTLED, against the guesser: _yesno_pick's return
value is UNRELIABLE (its (13,0) tilemap detector can
miss the open window) - in the live run it returned
False on a toggle that had in fact succeeded. The
event FLAG is the only verdict; _mansion_press_statue
no longer early-returns on it. SECRET KEY verified in
bag from RAM; the run also picked up CARBOS from the
1F (18,21) ball (unused - a permanent stat change is
Vlad's call). The mansion switch flag reads False
again once back on Cinnabar (per-visit behaviour).

BLAINE. Two more S22 corrections, both proven live.
(1) The quiz gate events are 681..686, NOT 680..685:
hidden-event gate index i sets event 680+i (FlagAction
counts from EVENT_CINNABAR_GYM_GATE0_UNLOCKED=680 with
the index itself). Proof: machine (15,7) set event 681.
The door pairing shifts with it: (9,3)<->681, (6,3)<->
682, (6,6)<->683, (3,8)<->684, (2,6)<->685, (2,3)<->686.
Quiz answers and machine coords were correct as
compiled. (2) The ceremony races a bare drain: with
the gates fixed, all six quizzes passed in one round
and Blaine was beaten (payout 4,653 = 99x47 proves the
fight), yet EV_BEAT_BLAINE sat unset because the
script's badge/TM38 sequence starts a beat after the
battle - beat_blaine now rides A until flag + TM38
land. Verified from RAM: 7 badge bits, EV_BEAT_BLAINE
(665), EV_GOT_TM38 (664), TM38 in bag, money 134,286
yen (replay: identical). All six gym trainers were
also beaten along the way (events 667-672).

SURF DEPARTURE FIX. surf_to failed Cinnabar -> R21:
Cinnabar's north exit cells are LAND shore cells (the
crossing water is R21's first row), so the walker
delivers you to the beach on foot and a bare surf step
cannot board. surf_to now boards (party-menu SURF)
whenever a leg starts un-surfed at a shore. Pallet
landfall (7, 14); Mum's heal used the (5, 2) -> talk
(5, 3) stance and cured Tentacool poison picked up on
R21 (HP ticking 44 -> 43 indoors - poison walks with
you). _mom_heal hardened to match (stance order +
fighting-walker exit; its old exit stage had failed
live after the heal landed).

VERMILION (Vlad's addendum). The tour's bag math broke
exactly as predicted: 20 stacks at Blaine, voucher +
rod = 22. TM06 and TM38 were deposited at the
Vermilion PC (bag 20 -> 18; both retrievable from PC
storage) - TM deposits only, as authorised. Fan Club:
the chairman at (3, 1) sits behind a table block; the
working stance is (2, 1) facing RIGHT (the compiled
(3, 2) is a table cell). BIKE VOUCHER (0x2D) verified
in bag from RAM. The Super Rod followed on R12
(Fishing Guru stance (1, 4); Fisher5's flag asserted
False at every checkpoint), bag exactly 20.

THE NPC THE MAP CANNOT SEE (the ride home). The R13
fence maze wedged both riders for ~20 minutes apiece
in the live run, and the first port replay wedged
again for 18. The root cause is not the maze: static
trainers are invisible to the tile model. R13's Bird
Keeper stands at (12, 4) - already beaten in this
lineage, so a permanent obstacle - and every shortest
path west funnels through his cell; _walk_fighting
burned 446 s bumping to (13, 4) and stalling. Worse,
R14's entry has a sealed pocket: crossing R13 at row 4
lands at (16, 6), a 4-cell pocket whose only exit cell
(15, 6) is occupied by another STAY Bird Keeper, while
row 10 lands in the open map (reachable region 400+).
_ride_or_cross now: tries candidate boundary rows
nearest-first, paths with LIVE NPC cells blocked
(sprite-table reads, the same 0xC200 addressing as the
boulders), walks with _surf_walk_to (it replans around
refused cells), and MOBILITY-TESTS each landing - the
reachable region from the landing cell, live NPCs
excluded, must reach 40 cells, else step back and try
the next row. Result: R13 -> R14 in 4 s, R14 -> R15 in
3 s, R15 -> Fuchsia in 3 s (against ~40 minutes of
wedging before the fix).

DRATINI. The port's stance search picked (15, 14) - a
shore segment fenced off by posts and unreachable in
its own passability grid (the search never checked
reachability); _safari_pond_stance now filters to
anchor-reachable cells. The second attempt caught
Dratini and then CRASHED in the bonus-grass phase
(_safari_settle's "safari RUN failed" inside _sz_nav)
and lost the catch with the session - the bonus block
is now wrapped so it can never cost the mission. The
live catch (probe158o3, stance (15, 7)): ONE entry,
FIRST cast, one unbaited ball - DRATINI Lv15. The
burn-out exit walk then engaged the standing hunt
policy: CHANSEY Lv23 CAUGHT (bait 1, balls 1 - a
long-standing target), VENONAT Lv22 and PARASECT Lv30
caught, SCYTHER Lv23 appeared once and fled. Tauros
never appeared. Final Pokedex 26. Media caveat: the
encounter/throw frames caught the bite-transition
wipe; the RAM/log evidence is conclusive.

COLD REPLAY (probe159): the whole port pipeline
re-driven from lapras-strength.state - seafoam_
crossing True in 69 s (money 115,123, identical),
mansion_secret_key True in 24 s (116,573, identical),
beat_blaine True in 32 s (134,286, identical),
super_rod_run True stage-wise + in legs (voucher,
rod, Fisher5 untouched, 136,751 at R12, identical),
safari_dratini True in 128 s - replay RNG differs, as
it must: Dratini fled 5 casts in entry 1 and was
caught in entry 2 (Slowpoke/Krabby/Psyduck joined the
replay lineage; dex 26 by a different road). Battle
RNG is not byte-identical and never claimed to be;
every deterministic span matched to the yen.

OPEN DECISIONS (Vlad's, untouched): Articuno - catch
call unmade, never engaged or sighted. Route 16
Snorlax - decision MADE 2026-11-10: CATCH (balls first,
Master Ball holstered, KO only if balls run out); it
gates the Fly leg, which also cashes the Bike Voucher
at Cerulean's Bike Shop for Cycling Road. Safari
leftovers: Chansey is now CAUGHT; Tauros and Scyther
still outstanding; Safari West still unreachable (grid
mis-model, _sz_nav dies at North (38,12)). TM shelf:
PC storage now holds TM02/21/24/29/34/46 + TM06 + TM38;
none taught, ever; Rare Candy, HP Up and the Mansion
Carbos unspent. Ahead: Giovanni's Viridian Gym, the
final rival fights, Victory Road, the Elite Four.

## 24. The Fly leg (probe160, port-verified probe161)

Vlad's orders (2026-11-10): collect Fly ("you don't want
to have to walk everywhere"), and the Route 16 Snorlax
gets CAUGHT - balls first, Master Ball holstered, KO
only if the balls run out. From the grand tour's chain
head (probe158/grand-tour.state, Fuchsia PC, Blastoise
Lv61 - it levelled on the tour).

ROUTE: the brief's "surface only" R19/R20 surf fails at
the plateau shore transitions, so the leg rode the
tour's plateau route into Seafoam's west door and made
a CAVE TRANSIT (the fuller-crossing precedent Vlad
authorised for the tour; Articuno and B4F untouched, no
boulder pushes - the cascade flags were already set).
A pure 1F transit does not exist; the working line is
1F -> B1F -> B2F -> B1F (ladder reset) -> B2F south ->
B3F -> the stilled pool -> B2F east -> B1F east -> 1F
east pocket -> out. Two engine truths fell out:
TilePairCollisionsLand is UNORDERED, and surf_path did
not apply the LAND pair table to on-foot steps at all -
Seafoam B2F's west column is sealed by the CAVERN
$20/$05 pair row. agent/world.py surf_path now refuses
land-pair-forbidden steps between two non-surf cells
(the same rule _bfs_steps applies), and the offline
floor-component analysis (SF1 2, B1F 3, B2F 4, B3F 6
ladder-linked components) is what made the transit
routable. Do NOT block live boulder sprite cells in
cave pathing: fallen boulders read as phantom sprites
and sealing (18, 10) walls off SF1's corridor.

Then the long way round on proven hops: Pallet -> R1 ->
Viridian -> R2 -> Viridian Forest -> Pewter (heal) ->
R3 -> Mt Moon -> R4 -> Cerulean (heal). Money +210 from
one trainer a ride fought: 136,251 -> 136,461.

THE BICYCLE (Cerulean Bike Shop): the bag was at 20
stacks and the shop script's GiveItem runs BEFORE the
voucher is removed, so at 20 stacks the exchange aborts
on the bag-full branch (verified live - the brief's
stack-neutral assumption is wrong). HM05 Flash was
deposited at the Cerulean PC first (Voltorb knows the
move; the item is retrievable; storage now also holds
HM05). The clerk at (6, 2) is talked to from (6, 4)
facing UP across the counter row. Verified from RAM:
BICYCLE x1, voucher consumed, EV_GOT_BICYCLE (192) set.

EAST/SOUTH: R9 -> R10 -> Rock Tunnel (Flash) ->
Lavender -> R8 gate -> Saffron -> R7 gate -> Celadon
(heal). Two gate lessons: hop rides strand on gate door
cells (the warp does not fire when a ride stops ON the
cell; the R8 crossing walks the door's BOTTOM cell
(8, 10) then steps through), and the R7 gate is crossed
on foot at (19, 10) -> Route7Gate (5, 4) -> (1, 4) ->
the west segment (11, 10), then a battling ride.

THE SNORLAX (Route 16 (26, 10); the stance EAST of it
is (27, 10) - the brief's (26, 10) is the Snorlax's own
cell, and an early walker "stuck" at (27, 10) was being
blocked by the Snorlax itself). Checkpoint saved before
the wake (never overwritten): Great x4, Poke x8,
Master x1, Flute x1 verified in the bag. Final battle:
flute wake -> switch to Oddish -> Sleep Powder (3-turn
sleep) -> switch to Blastoise -> Bubble CRIT 141 -> 68
(a crit at full HP cannot kill: 68 left) -> GREAT BALL
#1 -> CAUGHT, asleep at 68/141. Verified from RAM:
stored 23 -> 24, dex 26 -> 27, Snorlax Lv30 in the BOX
(party full), EV_BEAT (1225) set, balls after: Great
x3, Poke x8, Master Ball x1 NEVER THROWN. Party took
zero damage. Attempts disclosure: six earlier attempts
from the same checkpoint were discarded - all driver /
policy defects, no game failures (a policy that threw
at full HP into Rest windows and never entered the
Powder phase; two menu-steering wedges; a tooling abort
seconds after launch; a cursor assert after 2 throws;
throw-entry gates that failed on the wake turn). The
checkpoint rule was written for a crit accident; the
only crit was the planned full-HP Bubble. Gen 1 facts
banked: sleep does NOT break on damage; Rest's
self-sleep is exactly 2 turns; Snorlax's AI spams Rest
(heal + sleep) and Amnesia; it outspeeds Oddish, so
Powder must land before a Rest; Blastoise always acts
first. Battle-menu mechanics for the port: the main
menu cursor is (top_y 14, item, col) with FIGHT at
(0, 9) and PKMN at (0, 15); _advance_battle leaves it
on FIGHT; the move menu is top_y 12 with a 1-based
cursor byte; the party pick needs a confirming A on
the SWITCH/STATS/CANCEL submenu; text pages need A
presses (a passive wait stalls on the wake text); and
_use_bag_item cannot be used for the Poke Flute - it
verifies success by consumption and key items are
never consumed.

THE FLY HOUSE: row 9 is a continuous hedgerow fence
with NO gap; the gatehouse's south corridor is the
Cycling Road bike-check (a guard behind a counter at
trigger cells, NOT a passage) and Gate2F is a dead-end
viewing room. The real entrance is the CUT TREE at
(34, 9), whose 2x2 block straddles the fence between
the road (34, 10) and the east yard (34, 8) - the
brief's "through the Cut trees" made literal. Yard west
-> the gate's NORTH corridor (doors (24, 4)/(24, 5);
cross on row 2 - the gambler stands on row 3) -> out
at (17, 4) into the house plot -> door (7, 5) -> the
girl at (2, 3) facing RIGHT, talked to from (1, 3).
Bag was 19 stacks after the catch, so HM02 fit with no
Celadon deposit: HM02 x1 in bag, EV_GOT_HM02 (1230)
set, 20 stacks. The return trip re-cuts the tree (map
reload regrows it).

TEACH FLY - VERIFY FIRST: Pidgey's pokered tmhm
includes FLY (checked in the data AND pinned by
TestFlyLeg); its live moveset was [Gust] - one move,
Lv3. At the Celadon PC: pc_swap DIGLETT out / PIDGEY
in, teach via _teach_hm_free_slot's strict-append:
[Gust] -> [Gust, FLY]; Blastoise / Arcanine / Lapras
move bytes verified unchanged; HM02 not consumed.
End arrangement per the brief: PIDGEY STAYS IN THE
PARTY as the fly carrier, DIGLETT STAYS BOXED
(reversible at any PC). Two heal traps banked:
_heal_at_pc EXITS the Pokecenter afterwards, and a
full-HP party makes heal/ride calls no-op - check the
map, not the return value, before PC work.

THE FLIGHT: Celadon street -> START -> POKEMON ->
Pidgey -> FLY. The backend's _field_move cannot fly:
its B-press backout cancels the Fly map, so fly_to is
hand-driven. The map always opens on PALLET TOWN and
UP cycles the VISITED flyable towns - the live order
(read off the header) is Pallet, Viridian, Pewter,
Cerulean, LAVENDER, VERMILION, Celadon, Saffron,
FUCHSIA, Cinnabar. Counted presses are NOT reliable
(one run double-stepped and landed Cinnabar); the
steering signal is the header text itself, decoded
from the 0x9C00 tilemap (Gen 1 font A=0x80, space
0x7F; wWhichTownMapLocation at 0xCD3D does NOT track
the fly cursor in this build - it sat at 0xFF through
every press). Landing verified from RAM: Fuchsia City
(7) at (19, 28). Healed at the Fuchsia PC.

CHAIN HEAD: probe160/fly.state, sha256
3cf144f5079f7d463d01e5acfe0e68bef380dbc328e93d22
11a88fd4235936b7. Party (all full HP): Blastoise 61,
Arcanine 39, Voltorb 16, Oddish 23, Lapras 15,
Pidgey 3 (Gust/Fly). Box 18 (incl. Snorlax, Diglett).
Money 136,461. Dex 27. Badges 7. Bag 20 stacks incl.
Bicycle, HM02, Great x3, Poke x8, Master x1.

PORT (probe161): bicycle_exchange, snorlax_catch,
route16_fly_house, teach_fly, fly_to + _step_to_live
(the greedy live stepper for cells the model cannot
path) into run_real.py; the surf_path land-pair fix
into agent/world.py; TestFlyLeg (6 tests: wiring,
constants, Pidgey learnset parse, the Master-Ball
source pin, the town cycle order, the header decode)
- suite 157/157. FIDELITY: this leg IS cold-replayed,
through the ported code - probe161 re-ran every ported
function from the probe160 checkpoints and reproduced
every outcome: bicycle_exchange True (after two fixes
the verification caught: deposit_item needs the caller
inside the PC, and the shop stance needs a live-step
settle + an initiating A), snorlax_catch CAUGHT again
on ONE Great Ball (the catch is RNG; the policy and
mechanics are identical and verified), route16_fly_
house True, teach_fly True ([Gust, FLY], Diglett
boxed), fly_to Fuchsia True (map 7).

OPEN DECISIONS (Vlad's, untouched): Articuno - catch
call unmade, never engaged or sighted. Safari
leftovers: Tauros and Scyther still outstanding;
Safari West still unreachable. TM shelf: PC storage
holds TM02/21/24/29/34/46/06/38 + HM05 + Lift Key +
Potion; none taught, ever; Rare Candy, HP Up and the
Mansion Carbos unspent. Party arrangement: Pidgey in /
Diglett boxed (the Fly-leg brief's end state; Vlad can
re-shuffle anytime). Ahead: Giovanni's Viridian Gym
(Earth Badge), the final rival fights, Victory Road,
the Elite Four.

## 25. The Viridian leg (probe162, port-verified probe163)

Vlad's order (2026-11-11): the Earth Badge, #8, the
last one. From the Fly leg's chain head (probe160/
fly.state, Fuchsia PC, Blastoise Lv61, bag at 20
stacks). Fences held throughout: no Route 22 exit,
no Victory Road, no catches, no TM teaching, no
stat items, Articuno untouched.

FLIGHT + DEPOSIT: exit Fuchsia PC -> fly_to Viridian
(landing (23, 26), RAM-verified) -> Viridian PC:
deposit GOOD ROD (0x4D, superseded by the Super Rod)
verified from RAM - bag 20 -> 19 stacks, Good Rod x1
in PC storage. The deposit is the Sabrina lesson
applied BEFORE the fight: Giovanni's script gives
TM27 Fissure in the post-battle ceremony, and at 20
stacks the bag-full branch would have bounced it
(the script does allow a re-talk retry via
EVENT_GOT_TM27, but the badge run should not need
it). The gym's REVIVE item ball at (16, 9) was
deliberately NOT collected for the same bag
discipline.

THE ARROW FLOOR, COMPILED: the gym script's default
handler looks the player's cell up in
ViridianGymArrowTilePlayerMovement (scripts/
ViridianGym.asm) and, on a hit, simulates the pad
(StartSimulatingJoypadStates) with wJoyIgnore set -
12 triggers: (19,11) UP 9, (19,1) LEFT 8, (18,2)
DOWN 9, (11,2) RIGHT 6, (16,10) DOWN 2, (4,6) DOWN 7,
(5,13) RIGHT 8, (4,14) RIGHT 9, (0,15) UP 8,
(1,15) UP 6, (13,16) LEFT 6, (13,17) LEFT 12.
probe162e calibrated the semantics live: a slide is
up to N steps in the arrow direction, stopped early
by walls/sprites, triggers chain, ~48 frames/step -
(11,2) RIGHT 6 landed exactly (17,2); (18,2) DOWN 9
landed exactly (18,11). One anomaly banked: in
probe162c a DOWN 9 entered in immediate succession
after the (11,2) ride stopped 2 steps early at
(18,9); entered cold it runs the full 9. The ported
navigator therefore never trusts a predicted
endpoint - it re-reads the live cell after every
action and re-plans (BFS over the compiled grid +
slides, sprite cells read LIVE from
wSpriteStateData2 via _boulder_cell).

THE WALK-UP TRAP (probe162b's failure, fixed in
162c): gym trainers are STAY sprites, but a sight-
engaged trainer WALKS UP to the player and remains
on his walk-up cell after the battle. T5 (Blackbelt,
(10,1)) engaged at (10,5) and stayed on (10,4),
sealing the only column north; a static-sprite BFS
bumped it 160 times and died. The fix is threefold:
live sprite blocking, a learned set fed by
no-progress steps, and - if the road seals anyway -
exit + re-enter (sprites reset home; beaten trainers
stay beaten and do not walk up again; the re-entry
fallback was armed but not needed in 162c).

TRAINERS: the door-to-Giovanni road crosses exactly
two sight lines. T4 CooltrainerM2 (13,5), Rhyhorn 43
(event 86): Blastoise took zero damage. T5
Blackbelt3 (10,1), Machoke/Machop/Machoke 38 (event
87): zero damage, and the XP levelled Blastoise
61 -> 62 (203 HP) before Giovanni. Payouts +2,455.
The other six were never engaged. NOTE for flag
readers: beating Giovanni runs the script's
SetEventRange TRAINER_0..7, so all eight trainer
flags read TRUE after the badge although only two
were fought (verified: all False at entry, all True
in badge.state, money consistent with two fights).
The same script sets EVENT_2ND_ROUTE22_RIVAL_BATTLE
and EVENT_ROUTE22_RIVAL_WANTS_BATTLE - the game has
armed the Route 22 rival for the League leg; we did
not go west.

GIOVANNI: compiled team (parties.asm $FF format)
Rhyhorn 45 / Dugtrio 42 / Nidoqueen 44 / Nidoking 45
/ Rhydon 50, plus the LoneMove FISSURE on mon index
4 (Rhydon, move slot 3; special_moves.asm entry 8).
The OHKO threat is theoretical against this lead:
Gen 1 OHKO moves fail when the user is slower than
the target, and Rhydon (Spd ~60) never outspeeds a
Lv62 Blastoise. Blastoise soloed: 203 -> 127 HP
(76 damage across the whole gym run), Hydro Pump
5/5 spent, Bubble x12, Water Gun untouched; no other
party member took a point. Payout +4,950. Ceremony
ridden to completion and verified from RAM: 8 badge
bits (Earth present), EVENT_BEAT_VIRIDIAN_GYM_
GIOVANNI (81), EVENT_GOT_TM27 (80), TM27 x1 in the
bag (20 stacks again). Zero blackouts - the
two-blackout stop rule never came into play.

EXIT + FINISH: out on foot (replanning navigator),
healed at the Viridian PC. Chain head probe162/
viridian.state (sha256 174661d2...345e): Viridian
City (23, 28), all full HP - Blastoise 62, Arcanine
39, Voltorb 16, Oddish 23, Lapras 15, Pidgey 3;
money 143,866 (+7,405 on the leg); dex 27; badges 8;
bag 20 stacks incl. TM27, Master Ball x1 (never
thrown), Great x3, Poke x8. PC storage now also
holds the Good Rod.

PORT: viridian_gym + _gym_go / _gym_step / _gym_bfs /
_gym_slide_end / _gym_sprite_cells / _gym_settle /
_gym_exit in run_real.py (the full leg: PC exit,
flight, deposit, gym, two-blackout stop rule, heal).
Tests: TestViridianLeg x7 (arrow table parsed back
out of pokered's script and compared trigger-for-
trigger; Giovanni's party parsed from parties.asm;
slide endpoints on the compiled grid incl. a
sprite-blocked lane; the door->stance road exists;
fence pins: no Route22 / VictoryRoad in the source,
deposit wired) - suite 164/164. FIDELITY: this leg
IS cold-replayed through the ported code - probe163
ran viridian_gym from probe160/fly.state and the
endpoint matched the live chain head on every field
(map/position (23,28), money 143,866 to the yen,
party species/levels/HP/moves/PP, bag stack-for-
stack, box, dex 27, 8 badges, TM27 held, Good Rod
in storage, all event flags).

OPEN DECISIONS (Vlad's, untouched): the League leg
is next per the roadmap - Route 22 rival (now armed
by Giovanni's script), Victory Road, the Elite Four
+ Champion - and MOLTRES sits inside Victory Road
in Gen 1, so its catch call is Vlad's to make
before that leg runs. Still open: Articuno; Safari
Tauros/Scyther + West; TM shelf / Rare Candy /
HP Up / Carbos; party arrangement (Pidgey in,
Diglett boxed).

## 26. The road to Indigo — STOPPED at the Route 22 rival (probe164)

Vlad's kickoff (2026-11-11) carried one explicit ruling:
Moltres is LEFT ALONE. The leg ran prep + the rival and
stopped under the standing stop rule — two genuine
blackouts to the rival. Route 23, Victory Road and the
Plateau were never entered; Moltres/Articuno untouched;
chain head unchanged (probe162/viridian.state).

Prep (verified, reusable): the bag held ZERO healing
items, and Viridian Mart sells no potions at all (Poke
Ball / Antidote / Parlyz Heal / Burn Heal — the Gen 1
quirk). So: deposited S.S. TICKET + HELIX FOSSIL +
SILPH SCOPE at Viridian PC (bag 20 -> 17, all
retrievable), flew to Fuchsia, bought SUPER POTION x6 +
REVIVE x2 + FULL HEAL x2 at Fuchsia Mart (clerk across
the counter from stance (2,5) — buy_mart_item's default;
stance (1,5) is the counter tile itself and pathing
refuses it), flew back. Total spend 8,400 (700x6 +
1500x2 + 600x2, to the yen). Checkpoint:
probe164/prepped.state sha256 5be2f20e...37b.

The rival (compiled from Rival2Data's Route 22 set,
Squirtle line — matches the brief's expectation except
Exeggcute is Growlithe in this starter row): PIDGEOT 47 /
RHYHORN 45 / GYARADOS 45 / GROWLITHE 47 / ALAKAZAM 50 /
VENUSAUR 53. Trigger cells (29,4)/(29,5); event 1318
(beat) / 1319 (wants battle, verified armed at start).

Two driver defects were found and fixed first, neither
a blackout (both runs aborted in-battle, party intact,
disclosed per the Snorlax precedent): (1) the shift
prompt — when a trainer's mon faints, _advance_battle's
A presses answer YES to "Will VLAD change POKEMON?" and
open the party list (top_y 1, in_dialog True), where A
re-selects the active mon forever; ONE B press declines
cleanly (proven live, probe164 dbg3). (2) A silent-spin
branch: with Venusaur asleep and Arcanine dead, the
policy ordered Water Gun from Oddish — a move it does
not know — failing silently for 215 turns (a
no-progress watchdog now guards the driver pattern).

The policy (PP economy: Hydro Pump capped 2/2/2,
Water Gun/Bubble otherwise, Arcanine on Bite duty vs
Growlithe, hard rule "Gyarados/Alakazam are Blastoise's
fights", Oddish Sleep Powder plan for Venusaur) then
lost twice, fairly: Gyarados is the tax — Dragon Rage
is a flat 40 and pump #1 missed in every run (80% acc),
so Blastoise reached Alakazam at 63 HP and died to one
Psychic on the switch turn; Arcanine (134 -> 67 on a
crit Flamethrower switching into Growlithe) died to the
next; the Lv3-23 cascade cannot hurt Alakazam (Voltorb
Tackle = 1 dmg). The near-miss run (different RNG
stream) reached Venusaur with Blastoise at 21 HP and
the sleep landed — the fight is a weighted coin flip
on crits and pump accuracy, not a clean win. Per the
stop rule the leg halts here; grinding or further
attempts are Vlad's call. Post-blackout state preserved
at probe164/dbg4-end.state (Viridian, healed, money
67,733 — halved twice from the post-prep 135,466 on the
attempt line; the chain line is untouched at 143,866).

No port this leg: route22_rival does not exist until a
policy actually beats him. Battle-driver lessons banked
above (shift-prompt B-decline; move-membership checks;
watchdog) belong in any future trainer-battle driver.

## 27. The road to Indigo — completed (2026-11-12/13, probe165, port + cold replay probe166): the Silph playbook again, and the switch that was a coordinate swap

Vlad's call (2026-11-12) was the Silph precedent,
verbatim: "Grind first, then re-fight him." Executed
from probe164/prepped.state (the S26 prep checkpoint:
Viridian, healed, the 8,400-yen stock in the bag); the
chain head before it (probe162/viridian.state,
143,866 yen) is untouched.

**The grind (probe165a/b).** Venue picked from compiled
pokered pools: Pokemon Mansion 1F (Koffing 30/32,
Ponyta 28-34, Growlithe 34, Grimer 30, Weezing 37,
Muk 39 — ~610 avg solo XP/fight, the richest unfought
pool reachable without passing the rival; the Power
Plant tops out lower per fight). Lead-and-solo,
per-level checkpoints, HP gate 55% / damaging-PP gate
10, free Cinnabar PC heal trips (no item spend; the
bought stock stays reserved for the road):
Blastoise 62 -> 66 in 73 fights, 1 heal trip;
Arcanine 39 -> 48 in ~97 fights over two runs (the
first died on a Mansion-exit bug at Lv45 — the street
door is the WEST room's south mats (4-7,27), not the
(26,27) strip door — resumed from checkpoint), 3 heal
trips on the resume. Zero blackouts, zero spend.
Lessons banked: a probe file named `inspect.py`
shadows the stdlib and poisons imports; `fly_to`
needs a `wait_free` settle after loading a state (the
probe166 boundary race, below).

**The re-fight (probe165c) — won on attempt 1.** The
two S26 driver fixes rode along (B-decline on the
shift prompt; moveset-aware cascade + watchdog), plus
the policy delta that mattered: **Alakazam is
Arcanine's fight.** The S26 hard rule switched
Blastoise in and fed it a switch-turn Psychic at
63 HP; at Lv48 Arcanine stays in and Bites (Alakazam's
Defense is paper): Bite 123 -> 56 -> KO, Arcanine
untouched. Gyarados: Hydro Pump cap 2 — both pumps
hit, Blastoise took ZERO damage-dealt back (the S26
tax simply never landed). Venusaur slept first try
(Oddish Sleep Powder) and took Ember x3 from
Arcanine. Payout +3,445 -> 138,911 yen. Side effect,
reported not chosen: Oddish participated, levelled
to 24 and evolved into Gloom on the road (dex
27 -> 28).

**Route 23 (probe165d).** Viridian heal, the gate,
all five badge guards passed at their object
coordinates, one surf stretch (12,103) -> (11,70),
ending in front of the VR door at (4,32).

**Victory Road (probe165e + the endgame drives).**
1F: the "switch" is a boulder switch — BOULDER1
(5,15) in 18 pushes onto (17,13) [event 2327]; the
opened gate block's passable row is its NORTH row.
2F switch 1: (4,14) west/south onto (1,16) [event
1336]; gate 1; the long loop to the (23,7) ladder.
Fight toll in VR: Blastoise levelled 66 -> 67 in
trainer fights and the typed driver burned Hydro
Pump to 0 PP; trainer payouts +2,545 -> 141,456 yen.

Then the routing problem that ate the middle of the
leg. The design, read from the scripts:
`Route23SetVictoryRoadBoulders` (runs on Route 23
entry) hides 2F's BOULDER3 and resets both 2F switch
events and the 3F hole event; 3F's hole handler is
what shows BOULDER3 again (HideObject on the 3F
boulder that falls, ShowObject on the 2F one, event
1638). So switch 2's boulder does not exist until a
3F boulder falls through the hole at (23,15) — the
hole drop is mandatory, a branch state that tried to
push BOULDER3 directly was chasing a ghost.

Reaching the hole took three unlocks, each a lesson:

1. **The push-aware save-state BFS lied.** A BFS over
   (player cell, boulder cells) from the 3F landing
   exhausted at 406 states and "proved" the south
   unreachable — its step edges silently dropped real
   steps (held-input drift / frozen-player loads), so
   the exhaustion was over a subgraph. The engine is
   the only oracle: a hand-driven column-12 walk
   (rows 6 -> 11) walked straight into the band's
   north strip. A BFS whose edges are sampled steps
   must verify its step model before its verdicts
   are believed.
2. **dbmapcoord stores (y, x).** 3F's switch is
   scripted as `dbmapcoord 3, 5`, long read as cell
   (3,5)-the-wall or as a red herring. The macro emits
   `db \2, \1` and CheckBoulderCoords compares
   (Y, X) — so the switch cell is (3,5) after all:
   ordinary floor in the NW room by the (2,0) warp.
   Its boulder is B1 (22,3), which rides the top band
   west (row 1, leapfrogging with rows 0/2 as the
   return lane), drops into the NW room and pushes
   east (2,5) -> (3,5). The gate (block (3,5) -> $1d,
   cells (6-7,10-11)) opens the west platform; the
   (17,5) tile-21 stairs are the platform massif's
   only other door (pair (5,42) seals its edges), and
   (1,9)'s matching stairs drop into the south band.
3. **Tile 5 is a one-way texture, not a wall.** The
   south band was "sealed" by three separate wrong
   reads — B2's alcove plug (its second push is
   genuinely refused, destination tile 5), the west
   platform's (1,6) -> (1,7) refusal (pair (5,32)),
   and gate rows — while the real path ran through
   two tile-21 stairs cells and the gate the B1
   switch opens. Pair-collision forbids (5,32),
   (5,42), (5,65), (5,33); stairs (21) pair with
   everything, which is exactly how the floors stack.

The drop itself: B4 pushed east from stance (21,15)
onto (23,15); the fall and the dungeon warp process
when the PLAYER steps onto the hole cell after it —
the player lands on 2F at (22,16) with BOULDER3
visible at (23,16), pushed west x14 onto switch 2
(9,16) [event 1343]. Exit via gate 2's north row,
ladder (25,14) -> 3F (27,15), the east column,
ladder (26,8) -> 2F pocket, door (29,7) -> Route 23
(14,31) — the door warp needed an off-and-back-on
step. **Moltres (2F (11,5)) was never engaged** —
the route never enters its room or its sight; the
whole VR traverse from the 3F landing ran with zero
battles and money constant at 141,456 yen.

**Indigo Plateau.** North edge from (18,32), lobby
entered — and `heal_at_pokecenter` FAILS there: its
standard-layout assumption does not fit the Plateau
lobby. The nurse (sprite at (7,5)) is talked to
across her counter from (7,7); healed manually,
party full HP/PP (Hydro Pump back to 5). New chain
head: probe165/indigo.state, sha256 54a0d6c5…f47 —
Indigo Plateau (9,6), Blastoise 67 / Arcanine 48 /
Voltorb 16 / Gloom 24 / Lapras 15 / Pidgey 3, money
141,456 yen, dex 28, badges 8, bag 20 stacks (Master
Ball never thrown; the prep stock untouched: Super
Potion x6, Revive x2, Full Heal x2). The leg ends
here by design: the League is the next leg, gated
on Vlad's team and item decisions.

**Port.** route22_prep, mansion_grind, route22_rival,
route23_passage and victory_road (plus _ride_menu,
_battle_enemy, _exit_building and the VR machinery)
are in run_real.py; the manual lobby heal is encoded
as driven, with the heal_at_pokecenter failure noted
in the docstring. Suite 174/174 (10 new tests:
pokered switch-coord parses for VR2F/VR3F, push-table
chain checks, fence pins). Cold replay (probe166, from probe162/viridian.state
through the ported functions only): prep spend exact
(8,400 yen); grind True (Blastoise 66 in 71 fights /
1 trip, Arcanine 48 in 104 fights / 10 trips, 0
blackouts); the rival fight won identically (event
1318 set, money 138,911 yen exact, party untouched) —
but the ported verdict first read the event flag
inside the fight and raced the post-battle script
that sets it during the exit scene; the verdict now
reads after the scene ride. Route 23 passage True,
endpoint exact. Victory Road traversed and healed to
a state field-identical to the probe chain head —
after the same class of race in the heal verification
(the nurse restores member by member) was fixed with
a settle-retry verify; the re-run returns True and
lands at Indigo Plateau (9,6), money 141,456 yen.
Two read-too-early races, both in verification reads,
both fixed in the port; no gameplay logic changed.

## 28. The League — COMPLETE (2026-11-13, probe167): the grind, the gauntlet, the Champion, and the species table that lied

Vlad's call: "Grind a proper League team first (Lapras
and a third attacker up), then run it." The storyline is
done: all five fights won, the Hall of Fame reached on
screen, and the game landed back at Pallet Town (5,6) —
chain head probe167/post-league.state, sha256
e7660ae15c7e237074afb2e1909ed6c96bd9b41f803df153db026f378f264352,
money 125,855 yen, dex 28, badges 8. Zero blackouts in
the gauntlet.

**Phase 1 — the grind (all Pokemon Mansion 1F, Cinnabar
PC heal loop, lead-and-solo, per-level moveset audits,
zero blackouts in every segment, 0 yen spent).** The
battle driver's stock form A-mashes learn prompts and
replaces slot 1 — it had already cost Bite in the early
game — so the grind ran on a prompt-aware driver: screen
text decoded from the tilemap, a tripwire on every A
press, and deliberate answers from a per-species plan.
LAPRAS 15 -> 50 (two stays: 116 fights for Lv19 -> 35
and 175 for Lv35 -> 50, plus the short Lv15 -> 19
opening): SING accepted over WATER GUN at 16 (deliberate
this time — it is the team's sleep source, because of
the discovery below), MIST declined at 20, BODY SLAM
over GROWL at 25, CONFUSE RAY declined at 31, ICE BEAM
over BODY SLAM at 38 (NOT over Strength — Strength is
the party's only copy and the Victory Road return still
needed it for boulders), HYDRO PUMP declined at 46.
Final: [Sing, Ice Beam, Surf, Strength], 214 HP.
SNORLAX 30 -> 48 (263 fights): BODY SLAM auto-appended
into the free slot at 35, HARDEN declined at 41,
DOUBLE-EDGE over HEADBUTT at 48. Final: [Double-Edge,
Amnesia, Rest, Body Slam]. ARCANINE 48 -> 52 (54
fights; its Gen 1 learnset is empty — zero prompt
risk). Blastoise stayed 67: PP, not levels, is his
constraint.

**Discovery — Gloom does NOT know Sleep Powder.** The
live moveset at Indigo read [Acid, PoisonPowder, Cut,
Stun Spore]: Sleep Powder was auto-replaced by Acid at
the Lv24 evolution level-up during probe165's rival
fight (the stock driver's slot-1 mash again). Gen 1 has
no move relearner; it cannot be restored. Mitigation
adopted: Lapras's Sing is the sleep source (55% vs Sleep
Powder's 75%); Gloom's Stun Spore remains as paralysis
utility. Disclosed to Vlad in the leg report.

**Phase 2 — assembly.** Two more corrections to the
brief's assumptions, both from pokered: Gen 1's Indigo
Plateau Lobby has NO PC (nurse, mart clerk, guide,
Cooltrainer, link receptionist — no PC object), so the
final six were assembled at the Viridian PC; and there
is no land route from Indigo Plateau back into Victory
Road 1F (the plateau ride lands on Route 23's north
strip; the VR door pockets are sealed from the east), so
Lapras's second grind stayed at the Mansion and the
final crossing was flown with Pidgey aboard, the bench
swap done at Viridian on the way back. Deposited at
Viridian: Poke Ball x8, Great Ball x3, Repel x2, Super
Rod, TM27, HM01, HM02 (bag 20 -> 13 stacks; the stat
items — HP Up, Rare Candy, Carbos — stayed untouched in
the bag, as did the Master Ball, never thrown). Bench
slot: Voltorb over Pidgey (40 HP death-switch vs 15,
Screech lottery; Fly is useless inside the gauntlet).
Final six: Blastoise 67, Lapras 50, Snorlax 48,
Arcanine 52, Gloom 24, Voltorb 16. Stock-up at the
Indigo mart, to the yen: Full Restore x8 (3,000),
Max Potion x4 (2,500), Revive +6 -> 8 (1,500), Full
Heal +4 -> 6 (600) = 45,400 yen; money 141,456 ->
96,056. Pre-League checkpoint: probe167/pre-league.state
(sha256 a70352fd...).

**Phase 3 — the gauntlet** (field-menu care between
fights; no mid-battle item path, per Vlad's standing
decline). LORELEI: Snorlax soloed all five — Amnesia x2
wall (her Dewgong Rested mid-fight), one Rest at 59/231,
Double-Edge finish vs her Lapras; Snorlax to 49; payout
+5,544 -> 101,600. BRUNO: Lapras Surf one-shot Onix #1,
Snorlax took the Hitmon tax (236 -> 62), Blastoise's
Water Gun economy covered the rest; Machamp Surfed out;
+5,742 -> 107,342. AGATHA: Lapras Surfed Gengar-56,
Blastoise Water-Gunned Golbat and Haunter, Lapras back
for Arbok and the Lv60 Gengar (Surf 151 -> 35 -> KO);
Lapras to 51; +5,940 -> 113,282. LANCE: the bloodbath —
Lapras, Blastoise AND Snorlax all fainted (Dragonite's
Hyper Beams); Arcanine's Bite closed the last Dragonite
from 105 HP; +6,138 -> 119,420; the corridor care spent
3 Revives and 4 Full Restores to put everyone back at
full. CHAMPION: the redo's lines won it in 23 turns —
Lapras Ice Beamed Pidgeot, Arcanine Bit Alakazam (never
let Lapras face it), Blastoise Water-Gunned Rhydon and
ground Gyarados down, Arcanine Bit Venusaur 142 -> 0
for the win while Blastoise and Lapras fainted;
+6,435 -> 125,855. Hall of Fame verified on screen
(media: hall-of-fame.png); landing Pallet Town (5,6).

**The species table that lied (the leg's costliest
bug).** The probe runner's species constants came from
a parse of pokered's pokemon_constants.asm that did not
count the const_skip slots (the MissingNos). Every id
after the first skips was low by the skip count —
Pidgeot 0x7C for the true 0x97, Alakazam 0x7A for 0x95,
Venusaur 0x7F for 0x9A, Dragonite likewise. Every policy
branch keyed on those species silently never fired, in
both Champion attempts and (via Dragonite) in Lance's
fight: Blastoise Water-Gunned a Dragonite it was
supposed to Hydro Pump, Lapras Surf'd an Alakazam she
should never have faced. The first Champion attempt
ended one mon from the win with the whole bench dead;
its post-mortem (a ('switch', None) decision then
crashed the runner on a format string) produced the
engine's targetless-switch coercion. run_real.py's
hand-written SP_ constants were always correct; the
port's regression test recounts the constants from
pokered WITH the skips and pins all 27 League ids.

**Driver defects found and fixed along the way** (all
in the port): corridor care saved a state with the bag
menu still open, wedging every later walk (menus eat
directional presses) — _close_all_menus now runs after
every item use and again before every room transition
(party_lead's flow can leave the START menu open the
same way); a 0-PP move selection beeps and wedges the
move list forever — the decide-level PP guard
substitutes or switches, and the send path verifies by
PP/HP deltas; a stray ride-A answered a shift prompt
YES once, opening the party list mid-fight — the ride
no longer A-presses while a two-option menu is live,
and a party list found with a living active mon is
cancelled as the accident it is; the executor's walker
routes its first E4-room step through the leader's
cell, so room movement uses a step-verified BFS
(_step_walk) on the model's grid (Agatha's (5,1) door
approach is unreachable behind her — (4,1) works; the
world model also carries twelve maps named LancesRoom,
ids 105-117 — the game's real room, live-verified, is
113, pinned in _LEAGUE_ROOM_IDS); the field-menu item
helper flakes intermittently with nothing consumed —
corridor care retries once; the PKMN column steer races
the menu opening animation — the switch opening retries
whole; the slot confirm A can be eaten — it is verified
against the list still being open and re-pressed; and
a gauntlet wipe cannot be detected by party HP (the
blackout warp HEALS the party) — elite_four declares a
blackout on the halved money and waking outside the
room just fought.

**Port.** league_grind (prompt-aware Mansion grind +
learn plans), league_assemble (Viridian deposits +
bench swap + ported Route 23/VR return + the 45,400-yen
stock-up) and elite_four (fight engine, policies,
corridor care, room machinery, ending ride) are in
run_real.py. Suite 180/180 (6 new tests: wired
callables, the const_skip species recount, learn-plan
final movesets, Champion policy lines on stub snaps,
room/pump tables, fence pins). **Cold replay**
(probe167r, from pre-league.state through the ported
elite_four only): four attempts. Attempts 1-2 died in
Bruno on the menu races above (Lorelei's payout exact
both times: 101,600). Attempt 3 cleared Lorelei, Bruno
(107,342) and Agatha (113,282) — all exact — then died
on the START-menu transition into Lance's room.
Attempt 4, with all fixes in: Lorelei, Bruno, Agatha
and Lance ALL beaten with payouts exact to the yen
(101,600 / 107,342 / 113,282 / 119,420), then the
Champion fight was LOST — a genuine wipe on that RNG
line (Venusaur left standing at ~48 HP with Voltorb
the last mon out), detected and reported by the new
blackout check. The Champion is a marginal fight: the
probe's line won it with three fainted and Arcanine at
50 HP; the replay's line lost it by roughly one mon.
No fifth attempt was rolled — re-rolling until a win
would be RNG shopping, not verification. The shipped
chain head remains the probe run's post-league.state.

**Left open in the save** (all Vlad's calls): Articuno
(never sighted) and Moltres (decided: leave alone) —
the birds stay unengaged; Safari leftovers (Tauros and
Scyther never caught, Safari West unreachable, the bait
anomaly of S20); the TM shelf (8 TMs in storage) and
the unspent stat items (Rare Candy, HP Up, Carbos — all
still in the bag); dex completion beyond 28; and the
mid-battle item path, declined three times and not
re-offered. The main storyline — eight badges, the
Elite Four, the Champion, the Hall of Fame — is
COMPLETE.

## 29. Post-game leg 1 (probe168, 2026-11-13 + resumed 2026-11-17): the dex audit, two failed Safari hunts, and the sweep that took the dex from 28 to 65

Vlad's call after the League: keep going — Pokédex
completion and the Safari leftovers. This leg was
INTERRUPTED: the coordinator process was killed by a
runtime interruption on 2026-11-13 at ~16:31 JST,
mid-sweep, and never reported. The leg was resumed on
2026-11-17 from its own on-disk artifacts — the audit
ledger, the hunt log, and `work.state` (verified from
RAM at the resume: Celadon Mansion roof, ¥112,355,
dex 29) — not restarted. What follows is the full
account of both halves.

### The audit (Phase 1, pre-interruption)

`agent/dex_audit.py` (ported this leg from the probe's
`audit_data.py`; its output is byte-identical to the
probe's `ledger.json`) compiles every species'
reachability from pokered sources — encounter tables,
rod groups, prizes, trades, gifts — and closes over
level/item evolutions (trade evolutions deliberately
do not propagate). Verdict for a solo Red cartridge
with this run's one-way choices already spent
(Squirtle starter, Helix fossil, Hitmonlee):
**ceiling 124** = 123 obtainable + 1 of the 3
choice-locked Eeveelutions. The 25 unobtainable:
11 Blue exclusives (incl. the Pinsir/Magmar lines'
bases), 4 trade evolutions counted as evolutions,
the Kabuto line, Hitmonchan, Mew, and the 6 unchosen
starter-line species. Anomalies: none — every
unobtainable species has a stated reason. The full
ledger lives in the goal workspace
(`hidden_files/dex-ledger.json`).

### Safari hunt 1 (pre-interruption, 6 entries, ¥3,000) — CLOSED, failed

West WAS reached (the §28 "unreachable" note is
superseded). 40 encounters logged. **Tauros: 4
sightings, all fled. Scyther: 4 sightings, all fled.
Neither caught.** The bait A/B experiment completed:
**unbaited 11/23 caught vs baited 5/17 — unbaited
wins**; the target arm was set to U for the rest of
the programme. One new species fell out of the hunt:
Nidorina (dex 28→29). Per-target detail: each of the
8 target sightings took exactly 1 ball before the
mon fled (1 of Tauros's and 1 of Scyther's were
baited-arm; the rest unbaited).

### The sweep (resumed 2026-11-17) — dex 29 → 65

In chain order, each step RAM-verified with a named
checkpoint state in probe168:

- **Celadon (s2-celadon):** Eevee collected from the
  mansion roof (dex 30) — collected, NOT evolved; the
  either/or is Vlad's. Gloom→Vileplume and a boxed
  Exeggcute→Exeggutor by Leaf Stone; Slowpoke from
  the Celadon pond (Good Rod).
- **North loop (s2b-karp → s3-north):** the ¥500
  Magikarp bought; Mt. Moon yielded Zubat, Geodude,
  Clefairy and the 1F Moon Stone ball; Cerulean Gym
  water (Super Rod group 3) yielded Goldeen and
  Psyduck; the Pewter Museum back room gave the Old
  Amber; Route 3 gave Jigglypuff; Viridian Forest
  gave Caterpie and Metapod.
- **Cinnabar (s4a-omanyte → s4b-cinnabar):** Helix
  Fossil revived to Omanyte, Old Amber revived to
  Aerodactyl; the south-beach Super Rod stance
  (10,13) produced Poliwag (Good Rod), Staryu,
  Horsea and Shellder; Water Stones closed Starmie
  and Cloyster.
- **The grind (s5-grind):** switch-training at the
  Pokémon Mansion under the prompt-aware driver —
  Butterfree, Gyarados, Pidgeotto, Poliwhirl,
  Poliwrath (the third Water Stone), Kakuna,
  Beedrill, Raticate, Fearow, Electrode, Dugtrio,
  Dragonair, Dodrio, Venomoth, and Nidoking by Moon
  Stone. Final dex **65**.

Spends, to the yen. Leg start ¥125,855.
Pre-interruption: hunt 1 fees ¥3,000 + stones
(2 Leaf + 3 Water @ ¥2,100) ¥10,500 = ¥13,500
(balance at resume ¥112,355 ✓). This window: Poké
Balls ¥4,000 ×3 (Cerulean restocks), Magikarp ¥500,
trainer income +¥275, hunt 2 fees ¥2,500 (see
below). **Final money ¥97,630** — every figure
reconciles against the stage dumps.

### Safari hunt 2 (2026-11-17, 6 more entries authorised by Vlad) — CLOSED, failed

Policy per the authorisation and the hunt-1 verdict:
unbaited ball-only throws, rocks holstered, owned
dupes fled, stop early only if BOTH targets fell.
84 encounters logged. **Scyther: 4 sightings, 37
balls thrown (1 + 12 + 12 + 12 — three encounters
ran to the per-encounter ball cap), all fled.
Tauros: 0 sightings. Neither caught.** The budget
is spent; a further authorisation is Vlad's call.
Two honest complications: (1) entry 5 was cut short
by a service restart on the VM — its partial
encounters are in `hunt2_log.json`, but its ¥500 fee
died with the process, so the surviving chain paid
5 fees (¥2,500) for 6 entry sessions; no seventh
session was run to "make it up". (2) Across both
hunts the combined target record is Tauros 4
sightings / 4 balls and Scyther 8 sightings / 41
balls, zero catches — at a 4.3% encounter rate and
Gen 1 Safari flee mechanics, these two are a
long-tail grind, and the ledger notes Scyther has
an alternative source: Game Corner prize, 5,500
coins.

### What the sweep taught (all live-verified)

- **The nickname screen is a trap.** Fossil revival
  (any GivePokemon) asks "give a nickname?" AFTER the
  box write; A-mashing answers YES and lands on the
  nickname keyboard, which is not a dialog — every
  movement executor then spins forever. Answer NO
  with B presses until the dialog clears. The same
  root cause explained the pre-interruption "missing
  Eevee" mystery: `_GivePokemon` sets the dex bit
  BEFORE the box write lands, so a dex-only
  completion check snapshots mid-gift.
- **Evolution B-cancel.** The guarded advance's
  faint-B (skip the "hurt by poison" text) keeps
  landing while `menu_top_y` is stale at 12 through
  the EndOfBattle evolution window — and B there
  CANCELS the evolution. The grind variant presses B
  only while the enemy is alive. Two grinds first
  "succeeded" with zero evolutions before this was
  understood; their checkpoints were poisoned and
  deleted.
- **The learn prompt is a state, not a text.** It
  fires inside the battle-end sequence; once the
  YES/NO box replaces the prompt text, a text watcher
  is blind and the next A forgets slot 0 (the §28
  Sleep Powder pattern, repeated on Venonat's Lv30
  Stun Spore before the fix). The shipped classifier
  (`_learn_prompt_state` in run_real, ported this
  leg) reads screen text + menu bytes and names four
  states — decline / confirm-abandon (declining is
  TWO menus) / cancel-forget / evolving — and every
  advance step in the grind checks it before pressing
  anything. Venonat's Lv30 audit then passed with
  Tackle intact.
- **Learnset audits are engine-exact.** One learnset
  check per level-up, by the pre-evolution form, at
  exactly the final level gained (multi-level gains
  skip intermediate levels permanently — Pidgey lost
  its Lv5 Sand-Attack this way); an evolution at
  level L triggers a second check by the new form at
  exactly L (Gyarados learned Bite on evolving).
- **Disable can lock the driver's favourite move.**
  A wild Muk disabled Water Gun — `_last_damaging_move`'s
  pick — and the finish loop waited forever at the
  move list. `_pick_battle_move` (ported) excludes
  `wPlayerDisabledMove` (0xD06D). Two sibling stalls
  fell out of the same grind: the Gen 1 battle-menu
  cursor PERSISTS across turns (steer it back to
  FIGHT instead of pressing A onto ITEM), and a stray
  A can open the bag mid-battle (B out; Oak's "not
  the time" text loops on A forever).
- Mart inventories differ: Cinnabar sells no Poké
  Balls. Encounter deserts are real (MtMoonB1F's
  ladder room ~1 battle/600 paced steps vs ~19/300
  on the main floor). The executor's planner can
  spin at 99% CPU on some building exits — kill and
  reroute beats waiting.

### Port + state

Ported into the repo this leg: `agent/dex_audit.py`
(ledger builder, output verified identical),
`_pick_battle_move` / `_disabled_move_id` /
`_learn_prompt_state` in run_real.py, and 14 tests
(suite 223 → **237, all green**). The probe-side
machinery that did not generalise (the learned-graph
`live_nav`, the mansion DFS router, `pace_catch`,
the PC box-rotation helpers) stays in probe168 with
this section as its documentation.

**Final chain head: `probe168/s6-hunt2-e6.state`,
sha256 f2d0554204eda9f1fab5299e9478e4cf87089982a762c7aade1ff2fa58c9d840**
— Fuchsia Pokécenter, dex 65, money ¥97,630, badges
8. Eevee sits unevolved in box 3. Unspent as ordered:
Master Ball, Rare Candy, HP Up, Carbos; no TMs
taught; no new Safari entries beyond the two
authorised budgets.

### Left for leg 2 (58 obtainable + the Eevee choice)

Easy: Pidgeot (L36 grind), Ekans, Mankey→Primeape,
Abra, Machop, Tentacool→Tentacruel, Gastly, Drowzee,
Onix, Cubone, the Mansion commons (Koffing, Ponyta,
Grimer), Krabby (Cerulean group 3), the three
in-game trades (Farfetch'd, Mr. Mime, Jynx —
counterpart species owned or trivially re-caught),
Omastar (L40), and ONE of Clefable/Nidoqueen (one
Moon Stone remains). Grindy: Dragonite (L55),
Rapidash, Haunter. Location blocks: Cerulean Cave
(Arbok, Raichu, Golbat, Kadabra, Magneton, Hypno,
Ditto, Wigglytuff, Marowak, Rhydon), Seafoam wilds
(Golduck, Slowbro, Seel, Dewgong, Seadra — the
islands' wilds are not fenced, only Articuno is),
Power Plant (Pikachu, Magnemite, Electabuzz, and
the Zapdos static — deferred, not fenced).
Gated behind Vlad's decisions: the Eeveelution;
Porygon (9,999 coins) and Scyther's prize
alternative (5,500 coins); the second Moon Stone
for whichever of Clefable/Nidoqueen loses the first;
any further Safari entries for Tauros/Scyther; and
the fenced three — Articuno, Moltres, Mewtwo —
which stay unengaged unless Vlad says otherwise.

## 30. Post-game leg 2 (probe169, 2026-11-18): the easy block, the Moon Stone pair, Jolteon by Vlad's call, and Cerulean Cave — dex 65 → 98

Vlad's call (2026-11-18): "Kick off leg 2 — the easy
block + Cerulean Cave". Scope was exactly the "Easy"
list and the "Cerulean Cave" block of
`leg2-remaining.md`; the Grindy list, Seafoam, the
Power Plant, Game Corner prizes, Safari entries and
all TMs stayed out of scope, and the fenced birds +
Mewtwo stayed unengaged. Mid-leg Vlad settled the
Eevee either/or himself — "Jolteon — Thunder Stone
it" — and that one evolution was folded in. Chain:
`probe168/s6-hunt2-e6.state` (dex 65, ¥97,630) →
`probe169/s9-ditto.state` (sha256 131cd7f2…c71f,
dex 98, ¥645, on Cerulean Cave B1F). Every catch,
evolution and trade below was verified in RAM; saves
were taken per stage and never overwritten.

### The easy block (S0–S8): dex 65 → 87

Prep (S0): current box moved 3 → 9 (box 3 was full);
Ultra Balls ×30 + Greats topped to 20 for ¥46,800.

- KRABBY (S1) — Cerulean City's outdoor pond stance is
  unreachable by the compiled navigation (the grid
  marks the shore unwalkable and the DFS dies on the
  (9,14)→(9,16) ledge slide), so it was fished from
  the Cerulean GYM pool instead (Super Rod group 3 —
  same pool, probe168 precedent). First cast.
- ABRA ×2 (S1) — Route 24 grass pair. One is trade
  fuel, one stays (the chain rule: never trade the
  last specimen of a chain with unregistered members).
- MANKEY (S2a) — Route 5's grass is sealed inside
  one-way ledge enclosures the navigation cannot
  enter; Route 6's Red table is slot-identical
  (pokered-verified), so Mankey came from Route 6.
- MR. MIME (S2c) — Route 2 house, TRADE_FOR_MARCEL,
  gave 1 Abra. The trade driver (`_do_trade`) polls
  the screen text until stable — trade dialogs render
  over ~240 ticks and acting early desyncs the flow.
- EKANS + POLIWHIRL (S4a) — Route 10 grass / Super
  Rod group 5. Poliwhirl was already registered in
  leg 1; this specimen was the Jynx fuel.
- MACHOP + ONIX (S4b) — Rock Tunnel 1F. Onix, the
  block's 4.3% long tail, arrived at encounter 33 of
  the same pacing session as Machop (enc 7). Not
  parked.
- FARFETCH'D (S3) — Vermilion house, gave a Spearow
  caught on Route 11 (Spearow was already registered;
  pure fuel). DROWZEE from the same Route 11 pair.
- JYNX (S4b) — Cerulean house, TRADE_FOR_LOLA, gave
  the Route 10 Poliwhirl.
- GASTLY + CUBONE (S5) — Pokémon Tower. **The Silph
  Scope was sitting in PC item storage**: without it
  the Tower ghosts stay unidentified "GHOST" and one
  throw call steered onto HM03/Oak's scolding text
  and burned all 15 Great Balls. Withdraw the scope
  before any Tower work. Restock before the Tower:
  ¥33,000 at Fuchsia.
- TENTACOOL (S6) — Route 21 surf (100% Tentacool
  water). Docking back into Cinnabar uses the west
  water strip, not the planner.
- PONYTA / KOFFING / GRIMER (S7a) — Pokémon Mansion
  1F entrance corridor pair (8,26)/(9,26); Weezing
  and Muk were fled (Grindy list, out of scope).
- Grinds (S7b/c, `switch_grind_one`, standing
  DECLINE on every move replacement, per-level
  moveset audits all clean): PIDGEOTTO 18→36
  PIDGEOT (125 fights), MANKEY 28 PRIMEAPE (76),
  TENTACOOL 30 TENTACRUEL (111), OMANYTE 40 OMASTAR
  (129). The grinder requires the pupil to LEAD the
  party; calling it from inside a PC fails silently.

### The Moon Stone pair (S2c + S8): both evolutions done

**The brief's "one MOON_STONE remains in the bag"
was wrong** — verified absent from both the bag and
PC item storage at leg start. Both stones used were
uncollected world pickups, checked against pokered
event flags: Route 2 at (13,54), flag idx 25 (picked
up S2c), and Rocket Hideout B2F at (1,11), flag idx
125 (S8a; the B2F arrow floor defeats `_dfs` and
`_walk_fighting` — `explore_nav` is arrow-aware and
walked it cleanly). Route 2's stone → CLEFABLE;
the Hideout stone → NIDOQUEEN. (The third stone,
Mt. Moon 1F idx 104, was leg 1's Nidoking stone.)
Save immediately after one-shot pickups and
evolutions, BEFORE the heal/exit steps — a heal
assert cost two runs this leg.

### Jolteon (S10): Vlad's mid-leg decision

Eevee (box 3) → JOLTEON. Thunder Stone verified
from pokered before travelling: CeladonMart4FClerk
sells it, price ¥2,100 (`bcd3 2100`). Funds were
¥395 after the cave restock, so the stone was
funded by selling re-buyable vendor stock (1× FULL
RESTORE ¥1,500 + 1× MAX POTION ¥1,250 at Cerulean
Mart — the sell flow is the buy flow mirrored:
menuY 1, steer to SELL, bag index, quantity/confirm,
verify on the money delta). The fenced items were
never sold. Stone bought, Eevee withdrawn from
box 3, evolved, dex 89 → 90, screenshot taken, and
the party restored exactly (Jolteon filed in
box 10). Vaporeon/Flareon are now final as
unobtainable-by-choice.

### Cerulean Cave (S9–S16): dex 87 → 98, all ten

Encounter tables compiled from pokered per floor.
Entry is hand-driven — planner rides to
CeruleanCave1F spin forever from every origin (the
surf/portal leg): fly Cerulean → Route 24 → walk
(4,31) → surf the river down → the pond channel to
(6,12) → disembark (5,12) → door at (4,11).

- 1F: GOLBAT (enc 1), HYPNO, MAGNETON, ARBOK,
  KADABRA (no Teleport escape), RAICHU.
- 2F: RHYDON, MAROWAK, WIGGLYTUFF.
- B1F: DITTO. **Mewtwo was never engaged** — B1F
  work stayed on the west side (pacing pairs at
  x ≤ 22; the static sprite at (27,13) was never
  approached or interacted with).

The "Magneton curse": after Golbat filled the last
slot of box 9 (20/20), every catch was refused with
"The POKéMON BOX is full!" — no ball consumed, the
post-throw ride misread the refusal as "broke free",
and hours of desync theories followed (menu scroll
aliasing, stale species bytes — the stale-byte read
WAS real and is now double-read in `_hunt_paired`).
**Check box headroom before any hunt; a full box
fails silently.** Box switched to the empty box 10
and the curse lifted. Also from this floor: the
enemy species byte is stale during battle intros.

Surf inside the cave is pair-collision gated
(pokered `TilePairCollisionsWater`): in the CAVERN
tileset, standing on tile $05 facing $14 water is
refused ("No SURFing on LAPRAS here!") — the whole
north shore of 1F is $05. The only boardable
entrance-side cell is (25,9) ($15, facing down); the
harness `field_surf` macro also completes without
taking in the cave, so `_board_surf` drives the
party menu by its cursor bytes. B1F connects ONLY
to 1F (0,6), and the direct floor route to it is
walled by the CAVERN $20/$05 land pair-collision;
the working route is a ladder loop — surf to 1F's
west floor (landing (11,13)), (3,11) up to 2F, west
across 2F, (1,3) down onto 1F's $20 platform, (0,7),
up onto (0,6). The planner and the mansion DFS both
refuse these shore/platform regions; `_press_walk`
BFS-walks the raw compiled grid with verified
single steps, and `_step_warp` tolerates battles
eating a warp step.

The cave's ball economy drove two restock detours.
The 1F Nugget (5,0) sold for ¥5,000; surplus Revives
and Super Potions went too (S11: +¥10,850, Ultras
topped to 27 for ¥10,800). The 11-ball Rhydon fight
left the party with three faints (the next hunt
then hung in a battle the catch driver couldn't
advance) — heal trips are cheap insurance (S12).
For the endgame the bag was slimmed at the PC
(S13: heals/rods/coin case deposited; the deposited
MAX POTIONs and FULL HEALs were later withdrawn and
sold in S15a, +¥5,550 → 5 more Ultras for ¥6,000),
because the careful thrower's worst case grows with
bag depth (Ultra at index 12 made single throws
take minutes). The typed driver's flee can also
churn for minutes against cave mons; `_flee_manual`
is fully bounded and replaced it in `_hunt_paired`.

DITTO (rate 35, the cave's lowest) took five
encounters across four runs. The Sing detour was a
dead end twice over: the FIGHT move menu remembers
its cursor in BOTH axes (it opened on the bottom
row from Lapras's last-used move, so "Sing" was
Ice Beam until the column was steered too), and a
transformed Ditto can Sing back. The plain catch —
Blastoise leading, careful thrower, no switching —
took one ball in the spy debug and one attempt in
the real run (enc 8). Lesson: debug the thrower
against the actual target before inventing tactics.

### Spends (to the yen)

Start ¥97,630 → end ¥645. Purchases ¥116,700:
S0 balls ¥46,800; S5 restock ¥33,000; S9 restock
¥18,000; Thunder Stone ¥2,100; S11 Ultra top-up
¥10,800; S15a Ultra top-up ¥6,000. Sales income
¥19,150: FULL RESTORE ¥1,500 + MAX POTION ¥1,250
(S10); Nugget ¥5,000 + 5× REVIVE ¥3,750 + 6× SUPER
POTION ¥2,100 (S11); 3× MAX POTION ¥3,750 + 6×
FULL HEAL ¥1,800 (S15a). Trainer winnings observed
in RAM during travel: +¥565. Ledger balances
exactly. Final balls: Ultra 5, Great 3, Poké 0
(deposited), Master Ball 1 — never thrown. Rare
Candy / HP Up / Carbos unspent, still in the bag.
In PC item storage at leg end: COIN CASE, SUPER
ROD, GOOD ROD, POKE BALL ×3 (deposited S13).

### Port and what remains

Ported into `run_real.py` (suite 237/237 green):
`_specimen_count`, `_npc_cells`, `_do_trade`,
`_flee_manual`, `_throw_ball_careful`,
`_catch_current_careful`, `_hunt_paired`,
`_board_surf`, `_press_walk`, `_step_warp`,
`_SPECIES_NAMES_169`, with the cave-route and
box-headroom lessons in the section header.

Dex 98 / 124. Remaining (leg 3): the Grindy list
(Dragonite L55, Rapidash, Haunter, Weezing /
Machoke / Graveler), Seafoam wilds (Golduck,
Slowbro, Seel, Dewgong, Seadra — Articuno still
fenced), Power Plant (Pikachu, Magnemite,
Electabuzz; Zapdos deferred, not fenced), and the
decision-gated items (Porygon / Scyther prizes,
further Safari entries for Tauros/Scyther). The
fenced three — Articuno, Moltres, Mewtwo — stay
unengaged unless Vlad says otherwise.

## 31. Post-game leg 3 (probe170, 2026-11-18): the grindy set, Seafoam, the Power Plant — dex 98 → 112, and the funding saga that nearly ate the leg

Vlad's call (2026-11-18): "Kick off leg 3 — grindy
set + Seafoam + Power Plant wilds". Scope was
exactly the Grindy section + Seafoam wilds + Power
Plant wilds of `leg2-remaining.md`. Articuno stayed
fenced (Seafoam B4F never entered), Zapdos stayed
out of scope (deferred, not fenced — never
approached or interacted with), Mewtwo and Moltres
unengaged, no Safari entries, no Game Corner, no TM
teaching, Rare Candy / HP Up / Carbos unspent,
Master Ball still never thrown. Chain:
`probe169/s9-ditto.state` (dex 98, ¥645, Cerulean
Cave B1F) → `probe170/s5-done.state` (sha256
8e3ab527…c94f39dffc0bb0, dex 112, ¥2,011, Fuchsia
City). Every catch and evolution below was verified
in RAM; saves were taken per stage and never
overwritten.

### S0 — out of the cave, box prep

The B1F exit rode the s15a ladder/surf route (the
Max Revive at (18,1) was collected on the way out —
it funds S1; the Ultra Ball at (16,9) was skipped:
its south ledge pocket's return crossing defeats
the tile-BFS walker, v1 died at (9,7)). Clefable
was deposited and the current box switched 10 → 4
(empty) so the leg's catches and deposits had
headroom (§30's full-box lesson applied up front).

### S1 — funding: the Elite Four money tap that wouldn't

The leg started with ¥645 against a restock that
needed ~¥30k of balls and care. The classic Gen 1
money tap — an Elite Four re-run — turned into the
leg's longest fight, because the stock gauntlet
driver had a real defect: `_league_menu_move`
hardcodes switch fallbacks that never check the
target is alive (lance: Blastoise vs Gyarados →
"Lapras if alive else Snorlax"; champion and bruno
have the same shape). With the fallback fainted,
the party list refuses the switch, the
accidental-list cancel fires, and the fight
re-decides the identical switch until the turn cap
— S1 died at Bruno on exactly this loop, and S1c
died at Lance on its twin. §28's win had simply
never had the fallback fainted at those moments.

The fix (ported, see below): `_league_guard_switch`
validates every menu-path switch decision in
`_league_decide` — a non-viable target is replaced
by the best living non-active mon via `_league_pick`,
or by the active mon's strongest PP'd damaging move.

With the guard in, the runs went deep but the
Champion kept winning the war of attrition (the
corridor-care chain can only Revive + top up between
rooms; there is no mid-battle item path, by the
player's standing choice). The run log, honestly:

- S1 (unguarded): died at Bruno, switch loop.
  Nothing saved. S1b: died in a mart approach.
- S1c → S1e (bootstrap, ¥145 after selling the cave
  Max Revive +¥2,500 and buying Revive ×2 −¥3,000):
  Lorelei→Lance paid ¥23,364 gross; Champion
  blackout halved ¥23,509 → **¥11,754 banked**.
- S1f (care basket −¥10,000: Revive ×4, Super
  Potion ×4, Full Heal ×2): payouts again ¥23,364;
  Champion blackout → **¥12,559 banked**.
- S1g (side branch: Full Restore ×3 from the Indigo
  lobby's own mart — its list is ULTRA_BALL,
  GREAT_BALL, FULL_RESTORE, MAX_POTION, FULL_HEAL,
  REVIVE, MAX_REPEL, clerk at (0,5) behind the (1,5)
  counter, standard stand (2,5)): payouts ¥23,364;
  Champion blackout → ¥13,461 (a side branch, not an
  ancestor of the final head).
- S1h (canonical line, Full Restore ×4): Lorelei
  and Bruno banked (¥11,845), then the Agatha fight
  ABORTED on a party-menu open failure with the
  battle live (Gengar vs a sleeping, confused
  Lapras at 52/245) — saved mid-battle.
- S1j resumed that exact battle with a hand-mirrored
  elite_four loop tail (the stock loop can only
  start from the lobby): Agatha and Lance beaten
  (¥23,923), Champion blackout number five →
  **¥11,961 banked**.

Five Champion blackouts against §28's single win
settled it: the gauntlet is a coin flip weighted by
attrition, and each cycle's halving eats the gross.
Funding closed lean instead (S2).

### S2 — the lean restock

Sell the 34 Poké Balls, buy Ultra Balls to 14 and
Great Balls to 10 at Fuchsia Mart: ¥11,961 → ¥361,
which the hunts then lived within (below). Two
mart lessons: the SELL quantity selector lives in
the menuY-4 list row ("POKé BALL ×01 ¥100"), not at
menuY 8 — the first sell_many waited for a stage
that never comes, its blind A-ride wandered into
BUY and spent ¥11,000 in-memory; the process died
on its assert before any save, so the accident had
zero persistent effect. The fixed sell_qty steers
the quantity with UP taps inside the list row,
verifies the ×34 readout on screen, confirms once,
and rides only dialog text.

### S3 — the grindy set (Mansion switch-grind)

Pupils switch-trained at Pokémon Mansion 1F
(Blastoise the fighter, prompt-aware driver,
DECLINE every move replacement, per-level moveset
audits — all audits passed):

- HAUNTER — Gastly L20→25 (box 9), 21 fights after
  one wedged attempt was fled. Dex 99.
- WEEZING — Koffing L30→35, 53 fights. Dex 100.
- MACHOKE — Machop L15→28, 54 fights. Dex 101.
- RAPIDASH — Ponyta L34→40, 82 fights. Dex 102.
- GRAVELER — Geodude L8→25 (box 3), 41 fights.
  Dex 103.
- DRAGONITE — Dragonair L30→55 (box 1), in level
  bands (35/40/43/46/49/52/55) with a save per band:
  67+95+65+76+94+99+112 ≈ 608 fights. Dex 104.
  (Machoke / Graveler / Haunter stop at the
  mid-stage by design — their finals are
  trade-locked.)

The grind machinery had its own wedge:
`_finish_fight` (probe168/sweep_lib.py) steers the
battle menu back to FIGHT with `_steer_byte` on the
COLUMN byte — but _steer_byte presses up/down,
which toggles the ROW byte, so from the
post-switch PKMN cell (0,15) the two steers fight
forever and the fight dies on its 120 s cap (a
Mansion Grimer's Disable on the chosen move is the
other trigger: the loop re-selects the disabled
move's row and eats the "disabled!" text forever).
The durable pattern is flee-and-retry: when a grind
attempt aborts mid-battle, flee the wedged battle
(B out to the main menu, then `_run_away`) and
re-enter the grind fresh — every pupil completed
within two attempts of any wedge. The column steer
itself is fixed in sweep_lib (left/right presses).
Blastoise went L84 → L93 across the leg's fighting.

Mid-band-45 the S3d process was killed externally
(no traceback; VM memory pressure) — the banded
saves bounded the loss to three levels and S3d2
resumed from the band-40 save.

### S4 — Seafoam wilds (Articuno fenced, B4F never entered)

Travel is the grand tour's proven legs
(probe160a2): exit Fuchsia PC → `surf_to` Route 19
→ `surf_to` Route 20 → `_surf_walk_to` the west
door (48,5) → 1F landing (4,17). Hand-rolled
beelines all wedged on a swimmer's spot-dialog at
Route 20 (15,5) — in_dialog set, no battle, no
movement; surf_to's surf_path routing simply does
not hit it. Catches were Sing-assisted (Lapras
leads; one Sing attempt per target encounter via
`_use_move_at_menu`, then the careful thrower) to
fit the ball budget:

- SEEL L30 — 1F pace cells (5,8)/(6,8), Great
  Balls (2 spent on the floor). Dex 105.
- GOLDUCK L38 — 1F, the table's last slot; Ultra
  ×2. Dex 106.
- DEWGONG L38 + SEADRA L37 — B1F (4,12)/(5,12) via
  the (7,5) ladder; Great ×5 for the pair.
  Dex 107, 108.
- SLOWBRO — B2F (3,3)/(4,3) via the B1F (4,2)
  ladder; Great ×1. Dex 109.

Exit reversed the ladders and surf_to'd home.

### S5 — Power Plant wilds (Zapdos untouched)

Route prep produced the leg's worst discovery:
**Gloom and Voltorb are lost.** The Cerulean east
exit is blocked by the Cut tree at (32,13) (tile
0x55, measured live), and the team's only Cut user
was Gloom. A full census — the in-game PC withdraw
lists for all twelve boxes, plus the party — has
neither Gloom nor Voltorb anywhere. They were in
the party at leg 1's start (probe168/held.json:
Gloom L24, Voltorb L16) and were lost during leg
1/2's heavy box reorganization; the Pokédex owned
flags are unaffected (both species still count in
the 112), but the specimens — and with them the
team's only Cut and Flash users — are gone. No
fence was crossed to replace them (teaching an HM
to a new mon is a permanent-decision class the leg
was not authorised to spend).

The plant was therefore reached the long way:
Fly Lavender → ride Route 10 south segment →
Rock Tunnel in reverse (dark — `_walk_tile_leg`
ladder chain (37,17)→(23,11)→(5,3)→(33,25)→exit
(15,3), the ported traverse's own legs without its
Flash/Repel gates) → Route 10 north segment →
`_surf_walk_to` from the bank at (13,28) down the
river (the channel is x=16–17; surf_path covers
the whole leg, (13,28)→door = 105 steps) → the
plant door (6,39). The hunts paced at (12,28)/
(13,28) in the south-central room; Zapdos's room
was never entered and its sprite never approached;
no item ball was touched:

- MAGNEMITE + PIKACHU — the 2 remaining Great
  Balls could not carry two species (and a
  ball-less Sing attempt per encounter made the
  Great hunt crawl at ~90 s/encounter), so the
  commons were hunted with Ultra Balls directly:
  ×6 for the pair. Dex 110, 111.
- ELECTABUZZ — Ultra ×1 (asleep). Dex 112.

The S5b process was killed by a service restart
mid-hunt; the hunts were restarted from the
plant-entry save (S5c/S5d) with no loss beyond
time.

### Money trail (to the yen)

¥645 start → Max Revive sale +2,500 → Revive ×2
−3,000 → ¥145 → E4 payouts +23,364, Champion
blackout → ¥11,754 → care basket −10,000 → ¥1,754
→ E4 payouts +23,364, Champion blackout → ¥12,559
→ Full Restore ×4 −12,000 → ¥559 → Lorelei + Bruno
+11,286 → ¥11,845 → resumed Agatha + Lance
+12,078 → ¥23,923 → Champion blackout → ¥11,961 →
Poké Ball ×34 sale +3,400 → ¥15,361 → Ultra ×9
−10,800 → ¥4,561 → Great ×7 −4,200 → ¥361 →
trainer winnings on the S4/S5 travel legs +1,650 →
**¥2,011 final**. Balls: Ultra 5 +9 −2 (Golduck)
−6 (plant commons) −1 (Electabuzz) = ×5; Great
3 +7 −2 (Seel) −5 (B1F pair) −1 (Slowbro) = ×2.
Final party: Lapras 58, Blastoise 93, Pidgeot 36,
Seel 30, Golduck 38, Dewgong 38 (Seadra, Slowbro,
Pikachu, Magnemite, Electabuzz and the evolved
pupils are in box 4; Dragonite in box 4).

### Port and what remains

Ported into `run_real.py` (suite 241/241 green,
+4 tests): `_league_guard_switch` — validates
menu-path switch targets in `_league_decide`
(substitutes `_league_pick`'s best living
non-active mon, else attacks with the strongest
PP'd damaging move). Probe-side fixes kept with
the probe libs: sweep_lib's battle-menu column
steer (left/right), the flee-and-retry grind
wrapper, the Sing-assisted catch wrapper, the
reverse Rock Tunnel ladder chain. One tooling
caveat for future legs: the probe-side .state SRAM
box scanner (probe170/scan_boxes.py, MBC-register
poking) reads bank-3 boxes ≥10 as empty — the
in-game PC enumeration is the authoritative census
(it found box 10 intact when the scanner showed
zero).

Dex 112 / 124. Remaining (leg 4): twelve
obtainable species. Free to take: MUK (Grimer
L38 grind — a Grimer L30 sits in box 9; also a
1.2% Mansion 1F wild), KINGLER (Krabby L28 grind,
box 9), SEAKING (Goldeen L33 grind, box 3),
TANGELA (Route 21 grass, 5.1% — a wild catch, not
a trade). Vlad-gated: TAUROS and SCYTHER (Safari
entries need fresh authorisation; Scyther
alternatively 5,500 Game Corner coins), PORYGON
(9,999 coins), ZAPDOS (deferred, not fenced — a
go-ahead would un-park it), and LICKITUNG (Route
18 Gate trade, gives a SLOWBRO — the chain holds
exactly one, caught this leg, so a second Slowbro
from Seafoam B2F makes the trade free). Fenced
unless Vlad says otherwise: ARTICUNO, MOLTRES,
MEWTWO.

## 32. Post-game leg 4 (probe171, 2026-11-18): the free four, the Cut/Flash pair restored, and the throw that left the bag open — dex 112 → 116

Vlad's kickoff: "Kick off leg 4 — free four + re-catch
the Cut/Flash pair". Scope A was the four species
obtainable from owned stock or a plain wild catch;
scope B undid §31's quiet loss — Gloom (the Cut user)
and Voltorb (the Flash user) had vanished during the
leg 1/2 box reorganization, leaving the chain with no
Cut and no Flash. Vlad's kickoff explicitly authorised
the two HM re-teaches (the named exception to the
no-HM-teach fence, these species/moves only).

**The free four.** All three boxed grinds ran on the
Mansion switch-grind with DECLINE-all replacements and
per-level audits; every evolution was RAM-verified and
the specimen deposited back to its home box.

- MUK: Grimer L30 (box 9) → L38. Final moves
  [Pound, Disable, Poison Gas, Minimize], filed box 9.
- KINGLER: Krabby L15 (box 9) → L28. Final moves
  [Bubble, Leer, ViceGrip, Guillotine], filed box 9.
- SEAKING: Goldeen L15 (box 3) → L33. Final moves
  [Peck, Tail Whip, Supersonic, Horn Attack], filed
  box 3. (The first Goldeen attempt hit the grind
  driver's prompt-abort after 107 fights; the
  flee-and-retry shell finished it.)
- TANGELA: wild, Route 21. The route's only grass is
  a 6×6 island patch at x 8–13, y 4–9 (north end);
  the working landing is surf to (10,10) then one step
  up onto the grass at (10,9). Caught L30
  [Constrict, Bind, Absorb], 3 Ultra Balls in the
  successful hunt, filed box 3 at close-out.

Blastoise, the grind fighter, went 93 → 96 across the
leg. Dex asserted at each step: 112 → 113 → 114 →
115 → 116.

**The bag-list wedge (the leg's real find).** The
first Tangela hunts failed in a way that looked like
legendary bad luck: every Tangela "got away" after
exactly one ball, however many balls the catch was
allowed. Instrumented throws (probe171/dbg_throw*)
isolated it: after a ball is selected in the battle
ITEM list, the list menu STAYS OPEN (wMenuBoxTopY=4,
cursor resting on the thrown ball, a dialog pending)
while the throw resolves. The post-throw ride in
_catch_current_careful only presses A in that state,
the game ignores A there, the ride times out, and the
catch reports failure — the hunt then flees a live
battle. One B press closes the list back to the
battle menu (verified live). Two companion findings:
in_dialog reads True even at the settled battle menu,
so "menu live" can only be proven by _advance_battle's
cursor-wiggle test, never by the dialog flag; and the
party-list cursor is ADDR_MENU_ITEM alone (in that
menu ADDR_MENU_SCROLL holds the party count, not a
scroll offset — a summed getter reads garbage, which
broke the first Flash-test steer). The fix is ported:
_catch_current_careful's ride now B-closes a leftover
list (top_y 4) and proves the menu with
_advance_battle, and the same B-close branch was added
to the _catch_any and _throw_ball_ordered rides, which
share the throw-through-the-bag mechanism. With the
fix, Tangela took 2 balls in the verification run
(breakout, B-close, catch). The wedge also explains
past legs' ball spend on commons — attempts were
silently costing one ball + a flee each. Separately,
_hunt_paired referenced _PACE_DIRS, which the §30
port never brought over from probe169's catch_lib (a
NameError on first use); the constant is now defined
in run_real.py with a regression test. Suite 242/242.

**The Cut/Flash restore.** HM01 and HM05 were both
found in PC item storage (×1 each; HM05 had sat there
since the storyline's Fly leg) and withdrawn in S1.
Compatibility was verified from pokered base_stats
before teaching, per the verify-first rule: ODDISH's
tmhm list ends in CUT, VOLTORB's in FLASH.

- ODDISH: caught fresh on Route 24 grass, L12,
  [Absorb] — both remaining Great Balls spent across
  the hunt. Cut taught into the free slot:
  [Absorb, Cut]. NOTHING was replaced. Functional
  test: the executor cut Cerulean's east tree
  (32,13) and the party's arrival on Route 9 was
  RAM-verified (media: s4-tree-before/after.png).
- VOLTORB: caught fresh on Route 10 grass at the
  proven (8,7) patch, L16, [Tackle, Screech] — 1
  Ultra Ball. (The first S5 run hunted with the
  Great Ball stack S4 had just emptied; every throw
  failed instantly on the missing item. The script
  now asserts its hunt ball exists.) Flash taught
  into the free slot: [Tackle, Screech, Flash].
  NOTHING was replaced. Functional test: Rock
  Tunnel 1F frame brightness 67.79 (dark) → 134.02
  after using Flash from Voltorb's party sub-menu
  (sub-menu index 0 — the engine puts field moves
  first; the normalised screen text hides the cursor
  glyph, so selection was verified by consequence,
  media: s5-tunnel-dark/lit.png).

HMs are not consumed: HM01 and HM05 are both still
in the bag at leg end. Neither utility specimen was
ground further. Oddish/Voltorb are already dex-owned
species, so the count did not move for them.

**Money trail.** Start ¥2,011. One purchase all leg:
Ultra Balls topped up to 6 at Fuchsia Mart in S1,
−¥1,200 → ¥811, where it stayed. No sales, no E4
re-run (§31's attrition lesson respected). Ball
consumption in the persistent line: Ultra 6 → 2
(3 on the Tangela hunt, 1 on Voltorb), Great 2 → 0
(both on Oddish).

**Close-out state.** Healed at Fuchsia, Tangela
filed, census taken (SRAM scan + WRAM mirror for the
current box): 92 boxed across 12 boxes + 5 in party.
The current box at leg end is box 3 (Seaking and
Tangela there; Muk/Kingler box 9; the chain's only
Slowbro still unique in box 4 — the second Slowbro
was NOT caught, per the Lickitung fence). Two
standing-behaviour notes: heal_at_pokecenter leaves
by the exit mat, so PC work after a heal must
re-enter first; and s5-flash-lit.state boots with
the START menu open, so a following fly_to needs the
menus closed first (its START press otherwise
toggles the menu shut and its waits fail).

FINAL leg-4 chain head: probe171/s6-final.state,
sha256
b7e897a7ee03ddc10061bbd240774dbc8ee4dfccb5d86a56e909d29c43f39239
— Fuchsia Pokécenter, dex 116, ¥811, badges 8.
Party: Lapras 58 [Sing, Ice Beam, Surf, Strength],
Blastoise 96, Pidgeot 36 [Gust, Fly, Quick Attack,
Whirlwind], Oddish 12 [Absorb, Cut], Voltorb 16
[Tackle, Screech, Flash] — the utility pair rides
with the party again, all healed.

Dex 116 / 124. Remaining (leg 5) is exactly the
gated eight: LICKITUNG (Route 18 Gate trade for a
Slowbro — Vlad's separate call; the trade is only
free once a second Slowbro exists, and catching one
is bundled with that call), TAUROS and SCYTHER
(Safari — two budgets already spent, fresh
authorisation needed; Scyther alternatively 5,500
Game Corner coins), PORYGON (9,999 Game Corner
coins), ZAPDOS (deferred, not fenced — a go-ahead
un-parks it; its Power Plant room was again not
entered this leg), and the fenced three: ARTICUNO,
MOLTRES, MEWTWO.

## 33. Post-game leg 5 (probe172, 2026-11-19): the Lickitung trade — a second Slowbro, a walking trader, and the census that proved the first one never moved — dex 116 → 117

Vlad's kickoff (widget tap, 2026-11-19): "Kick off
the Lickitung trade — catch a second Slowbro first
so Slowbro stays owned". The leg's whole point is
the ordering: the chain's only Slowbro specimen sat
in box 4, and trading it would have un-owned the
species. Catch a spare, trade the spare, prove the
original never moved.

**The trade, verified from pokered first.**
data/events/trades.asm: `npctrade SLOWBRO,
LICKITUNG, TRADE_DIALOGSET_CASUAL, "MARC"` — used
in ROUTE_18_GATE_2F. The NPC is a YOUNGSTER at
(4,2), WALK LEFT_RIGHT — the only NPC on 2F (that
walk pattern matters below). Internal species IDs
are NOT dex numbers: SLOWBRO is 0x08, LICKITUNG
0x0B (the first census script keyed on 0x6C and
found "no Slowbro" — 0x6C is EKANS).

**S0 census.** A full-storage census was built
first (probe172/census_lib, now ported as
_box_census): the current box is read from WRAM
(wBoxData 0xDA80), the other eleven from SRAM
(banks 2/3) — SRAM's copy of the current box can
lag, and did: SRAM box 3 read empty while WRAM
held leg 4's Seaking/Tangela filings. Ground
truth at leg start: 92 boxed + 5 party = 97
stored, dex 116, ¥811, Ultra Balls ×2 in the bag.
The original Slowbro, exactly one specimen: box 4
slot 3, L37, moves [29, 45, 55, 110], OT 25522,
exp 50653, DVs [72, 115]. That fingerprint is the
leg's close-out proof target.

**The catch.** Seafoam Islands B2F (Red table):
slot 9 is SLOWBRO L37 at 3/256 ≈ 1.17% of
encounters; catch rate 75. The descent to the B2F
north pocket reuses leg 3's chain with one
correction — entry is by the EAST door only. The
west cove is sealed from the sea (a boulder wall
at x=43; eastward presses at rows 2–13 all
refused, the only gap is the y=14 south channel,
and north from the channel into the cove is
refused too), so the island is entered from the
south channel to the east door warp (58,9), and
B2F's north pocket is reached only via the B1F
center room ladder (4,2). The first hunt (S1) saw
three Slowbro in 43 encounters but spent both
Ultra Balls on the first sighting and was
discarded at the pre-hunt state; the kept line
re-hunted from there.

Restock, within the brief's funding rule (sell
re-buyable non-fence vendor stock only): PC item
storage held NO Poké Balls — _pc_count reads 0 in
RAM; the leg-2 record of ×3 was stale. Fuchsia
Mart does not stock Poké Balls at all (its list:
Ultra Ball, Great Ball, Super Potion, Revive,
Full Heal, Super Repel). So: sold the bag REVIVE
×1 (+¥750 — re-buyable at that same mart) and
bought GREAT BALL ×2 (−¥1,200, list index 1).
Money ¥811 → ¥1,561 → ¥361. The successful hunt:
encounter 52, Slowbro L37, Sing landed (enemy
status byte 0x7, asleep at full HP 127/127);
Ultra Ball #1 broke out, #2 caught. The two Great
Balls were never thrown.

**Seafoam exit lesson.** The east door dumps the
player ON FOOT on the island's east beach at
(58,10), and the sea east/southeast of the island
is a separate surf-graph component with no route
to Route 19's edge — surf_to(R19) fails there.
The way home: board Surf south at (61,11)→(61,12),
surf_to Cinnabar along the y=14 south channel
(the graph connects (61,12) all the way west),
then Fly to Fuchsia. (The beach's east edge at
(62,10) is a 0x3A shore tile — not standable, not
boardable; the south edge is the boarding side.)

**The trade.** Fuchsia → Route 18 on rows ≤10
(the Bird Keepers' sight lines are rows 11/13/15;
no trainer battle was fought all leg) → gate east
door (40,8) → 1F → stairs (6,8) → 2F. There,
_do_trade FAILED: it snapshots _npc_cells once
and talks to the snapshot cell, but the youngster
walks his LEFT_RIGHT patrol — by the time the
player stands adjacent, he has moved, and every
attempt talks to air. The fix is ported as
_do_trade_live: re-read the NPC's current cell on
every attempt, stand adjacent, re-read, face the
live cell, then talk; the dialog ride is
_do_trade's own (YES to the yes/no, pick the
give-species from the party list). It traded on
the first dialog: the fresh Slowbro out, LICKITUNG
"MARC" L37 in (OT 14261 — the NPC's, as a traded
mon should be), dex 116 → 117 verified in RAM.
Gate exit warps are direction-sensitive: stepping
DOWN onto (7,4) from (7,3) does not fire it;
stepping EAST onto it from (6,4) does.

**Census proof (the point of the leg).** Final
census against census_start.json: box 4 slot 3 is
byte-identical — Slowbro L37, moves [29, 45, 55,
110], OT 25522, exp 50653, DVs [72, 115]. The
original was never in the party, never traded.
Lickitung is filed in box 3 (the current box) slot
17: L37, moves [23, 50, 111, 21], OT 14261, exp
50653, DVs [52, 190]. Stored total 93 boxed + 5
party. The deposit ran into §32's standing note
the hard way: heal_at_pokecenter leaves by the
exit mat (Fuchsia doorstep (19,28)), and every PC
opener fails from there — re-enter first, then
deposit. heal_at_pokecenter's docstring now says
so explicitly.

**Money trail.** Start ¥811. REVIVE sale +¥750 →
¥1,561. GREAT BALL ×2 −¥1,200 → ¥361. Nothing
else moved all leg (no trainer winnings, no other
purchases); end ¥361. Balls: Ultra 2 → 0 (both on
the catch), Great 0 → 2 (bought, unthrown, still
in the bag).

**Ports.** _box_census + _parse_box_data +
_current_box_num + _box_find_species (the
authoritative storage census), _party_needs_heal
(the raw-WRAM hurt check — a back-to-back
heal_at_pokecenter starts wherever the first
heal's exit left the player and fails, so route
code now heals only when someone is hurt),
_do_trade_live (walking-NPC trades), and the
heal_at_pokecenter docstring warning. Suite
249/249 (was 242; +7 census/heal tests).

FINAL leg-5 chain head: probe172/s2-final.state,
sha256
31b670f6ab96f589d1bb802e0b7cdaf36f119bb63af18d39b4079ec2846b520e
— Fuchsia Pokécenter, dex 117, ¥361, badges 8.
Party: Lapras 58, Blastoise 96, Pidgeot 36,
Oddish 12 (Cut), Voltorb 16 (Flash), all healed;
the fresh Slowbro traded away, Lickitung filed
in box 3, the original Slowbro untouched in
box 4.

Dex 117 / 124. Remaining is seven, every one of
them Vlad's separate call: TAUROS and SCYTHER
(Safari Zone — two budgets/12 entries already
spent in leg 1 with zero catches, so a fresh
authorisation is needed; Scyther alternatively
5,500 Game Corner coins), PORYGON (9,999 Game
Corner coins), ZAPDOS (deferred, not fenced — a
go-ahead un-parks it), and the fenced three:
ARTICUNO (Seafoam B4F — transited B3F this leg,
B4F never entered), MOLTRES, MEWTWO.

## 34. Post-game leg 6 (probe173, 2026-11-22): Safari round 3 — funded by a Champion run, and the Zone wins again — dex 117 → 117

Vlad's call (2026-11-22): "Authorise another Safari hunt —
Tauros and Scyther, unbaited throws". Budget shape as
rounds 1–2: up to 6 entries, stop early if both land.
Neither did. Round 3 in one line: **Scyther 4 sightings /
4 balls / 0 catches (every one fled after exactly one
throw); Tauros 0 sightings; 28 encounters over 6 entries;
dex unmoved at 117.** Combined across all three rounds:
**Tauros 4 sightings / 4 balls, Scyther 12 sightings /
45 balls, ZERO catches.**

### Tables re-verified before hunting (pokered)

`data/wild/maps/SafariZone*.asm`, Red: SCYTHER — Center
slot 9 (index 8, ≈4%, L23) and East slot 10 (≈1%, L28);
TAUROS — West slot 9 (≈4%, L26) and North slot 10 (≈1%,
L28). Round 2's routing (Center for Scyther, West for
Tauros) is what the data supports; round 3 kept it.

### Funding (start ¥361 — not even one ¥500 entry)

1. **Sales of re-buyable non-fence stock** (withdrawn
   from PC storage first): POTION ×1 +¥150, REPEL ×2
   +¥350, POKE BALL ×3 +¥300, GREAT BALL ×2 +¥600 (from
   the bag) → ¥1,761. Fenced items untouched: the HMs,
   the TM shelf, CARBOS, all key items. Mart lesson
   banked: after a sale the clerk flow sits in the item
   list, not the BUY/SELL menu — `_mart_sell_stack`
   assumes the menu, so consecutive sales need an
   exit-and-reopen per stack (the §-era `sell_many`
   pattern).
2. **One Elite Four run** (the brief's hard rule: one
   run, complete or first blackout, never feed repeat
   Champion attempts). Party assembled for it: Lapras 58,
   Blastoise 96, Pidgeot 36, Snorlax 54, Arcanine 52,
   Dragonite 55; one REVIVE bought at the Indigo lobby
   mart (−¥1,500 → ¥261). The run **completed**: Lorelei
   +5,544, Bruno +5,742, Agatha +5,940, Lance +6,138,
   Champion +6,435 → **¥30,060**. It was not comfortable —
   Lapras, Blastoise and Snorlax all fainted in the
   Champion fight and Arcanine (L53) + Dragonite closed
   it — but with `_league_guard_switch` in, the §31
   five-blackout attrition pattern did not repeat.
   Levels after: Lapras 60, Blastoise 97, Snorlax 55,
   Arcanine 53. (Process note: the post-HoF fly-home
   loop hung silently for ~7 minutes after the win; the
   run's `s0-after.state` checkpoint was intact and a
   fresh stage flew home from it. Checkpoints over
   processes, again.)
3. Entries: 6 × ¥500 = −¥3,000 → **¥27,060** at leg end.

### The hunt

Machinery: probe168's `hunt.py` + round 2's entry flow,
unbaited-only (`force_arm "U"`), per-entry checkpoints
`s1-hunt3-e{n}.state`, full log in probe173's
`hunt3_log.json`. Catch box switched to the empty box 5
before entry 1 (§30's lesson; box 3 had only 2 free
slots). Throw-path sanity: entry 1 was run alone first —
7 encounters, every throw
resolved (catches and clean flees, no stuck/"?" outcomes)
before the remaining 5 entries were committed.

Aggregate (per-entry checkpoints `s1-hunt3-e{n}.state`;
the log is cumulative): **28 encounters, 28 balls
thrown** — every encounter resolved in exactly one
throw. Entry 1 (run solo first as the sanity pass):
7 encounters, 0 sightings. All 4 Scyther sightings
fell in entries 2–5; entry 6 added a single encounter
and no sighting. Tauros: no sightings in any entry —
West exposure per entry is the tail of the step budget
after the Center phase, and at ~4% the expected yield
over the round was under one sighting; round 1's 4
sightings remain the anomaly, not the norm.

(The encounter total is lower than round 2's 84: see
the owned-set bug below — every encounter this round ran
the full throw ride instead of an instant flee, so
entries burned their 500 steps on battle frames. Target
exposure is what matters and Scyther's 4 sightings at
~4% of Center encounters is in line with the table.)

**The owned-set bug (round 3's engineering find):**
`hunt.py`'s owned set was built as party +
`_box_species(emu)` — and `_box_species` reads only the
CURRENT box. With the catch box switched to empty box 5,
the owned set came up nearly empty, so all 11 bycatch
"unowned" engagements threw a ball instead of fleeing:
Rhyhorn, Nidoran-M, Doduo, Exeggcute, Nidorina,
Nidorino, Venonat, Nidoran-F, Parasect, Paras, Venomoth
— all dupes, all filed in box 5. No target was affected
(targets are always engaged), but a future hunt should
flee dupes properly. PORTED: `_all_box_species(emu)`
(the full `_box_census` union) for owned sets, +1 test.
Companion find: SAFARI_SPECIES had no name for 0x0F —
it is NIDORAN_F (pokered `pokemon_constants.asm` $0F;
the East-area slot-7 encounter, logged nameless in all
three rounds). Added to SAFARI_SPECIES /
SAFARI_CATCH_RATE / SAFARI_SPEED (mirroring Nidoran-M's
row; the two are statistically identical).

### Close state

Party restored to the leg-5 arrangement (Snorlax /
Arcanine / Dragonite back in box 4; Oddish + Voltorb
back in the party; current box 3). **Chain head:
`~/workspace/pokemon-play/probe173/s2-final.state`,
sha256 `93c65d7420a71f9e5f046b7a7b979af07799dd0d8a40c17b612426ddf8f9735b`**
— Fuchsia Pokécenter, healed, **dex 117**, **¥27,060**,
party Lapras 60 / Blastoise 97 / Pidgeot 36 / Oddish 12
(Cut) / Voltorb 16 (Flash). Census: 104 boxed + 5 party
(93 + 11 round-3 dupes in box 5). Ports: `_all_box_species`
+ the NIDORAN_F table entries; suite **250/250**.

Remainder (7, all Vlad's calls): Tauros + Scyther
(Safari round 4 would need a fresh authorisation;
Scyther alternatively 5,500 Game Corner coins), Porygon
(9,999 coins), Zapdos (deferred, not fenced); fenced —
Articuno, Moltres, Mewtwo. Fences held all leg: no Game
Corner, Zapdos unengaged, no TM/HM teaches, no stat
items, Master Ball never thrown.

## 35. Post-game leg 7 (probe174, 2026-11-22): ZAPDOS — the deferred bird, caught on Ultra Balls — dex 117 → 118

Vlad's call (2026-11-22): "Go for Zapdos — restock
Ultra Balls and clear the Power Plant". Zapdos had been
deferred-not-fenced since the storyline; the tap
un-parked it. The Master Ball stayed unthrown — the
tap specified Ultra Balls, and the run's perfect
streak survives.

### Verified from pokered before travelling

- `data/maps/objects/PowerPlant.asm`: the bird is
  `object_event 4, 9, SPRITE_BIRD, STAY, UP, ...,
  ZAPDOS, 50` — a static L50 at (4,9); the live sprite
  table at the stance confirmed pic 0x9 at (4,9).
- `base_stats/zapdos.asm`: catch rate **3**, stats
  90/90/85/100/125. `evos_moves.asm`: its next learn
  is Thunder at **51**, so at L50 it carries only
  THUNDERSHOCK + DRILL PECK (its caught summary page
  agrees).
- The catch algorithm (`engine/items/item_effects
  .asm`), Ultra Ball: Rand1 uniform on [0,150]; sleep
  subtracts 25; the first gate passes iff Rand1−25 ≤
  catch rate 3 → 29/151 ≈ **19.2%**. Then Rand2 ≤ X,
  X = min(((MaxHP·255/12) / (HP/4)), 255): at full HP
  X = 85 → ≈33.6%, so ≈**6.5% per ball** at full HP
  asleep; below 1/3 HP the second gate is free and
  the rate caps at the 19.2% gate. Chipping matters —
  but only if it cannot KO.
- Chip math: Lapras's live Attack reads **164**, not
  the ~115 the base stats suggest — stat EXP from a
  game's worth of work. Against the bird's live
  Defense 101, the Gen 1 formula gives Strength
  (80, no STAB) ceilings of **69 non-crit / 131 crit**
  — exactly one provably safe Strength from 156 HP,
  and none after it. The driver gates on that bound,
  computed from live RAM every time.

### Restock and route

Fuchsia Mart: ULTRA BALL ×20 (−¥24,000) + SUPER
POTION ×2 (−¥1,400) → ¥27,060 → **¥1,660** (potions
never used; no sales, no money battles). Route: Fly
to Cerulean → the restored Cut tree at (32,13) →
Route 9 → Route 10 → the plant door. Two banked
route facts: the ride threaded Route 9 without a
single trainer battle (Lapras arrived 259/259, full
PP), and the river boarding is `_surf_walk_to`'s job
— a manual `_board_surf` from the (13,28) bank fails
(its front tiles are land: 0x2c/0x3a; the surf_path
machinery boards internally and covers the whole
(13,28) → door (6,39) leg, 105 steps). Inside, the
model path entry → (4,10) is 157 steps and walked
clean. Pre-engagement checkpoint:
`probe174/s2-prezapdos.state`.

### Two incidents before the fight was won

1. **Save states carry held joypad input.** The
   checkpoint was saved at the end of a westward
   step; on load the player drifted west on the held
   LEFT and wandered into a wild Voltorb battle
   before any deliberate input. Two stage launches
   died on this (one read the previous battle's
   stale enemy struct mid-intro and aborted on
   assert; the next fought the struct check against
   a battle that was never Zapdos). Neither reached
   the bird; no balls were spent. The post-catch
   state drifted the same way — out of the plant to
   Route 10 (2,40) — harmless once named. Fix,
   ported as `release_held_buttons`: release all
   eight buttons after any load, prove the position
   stable before the first input, and save chain
   heads only after releasing.
2. **The battle menu remembers its cursor.** After
   a ball throw the menu reopens at sig **(14, 1, 9)**
   — the row the ITEM flow left behind — not
   (14, 0, 9). Fight attempts 1 and 2 both ran
   Sing → Strength → first throw broke → then
   wedged forever on rides that demanded the exact
   FIGHT sig (attempt 1's hand-rolled ride also
   A-pressed into the move list, TOP_Y 12). The
   diagnosis was proven on a scratch wild battle
   (menu bytes printed pre/post throw), and the fix
   is `_fight_cursor`: steer (item, col) back to
   (0, 9) before `_use_move_at_menu`, with
   `_ride_to_battle_menu` as the only rider.

Also banked: `_battle_enemy`'s level/max HP come
from the party-struct copy and read garbage
mid-battle (L125 / 984 against the real L50 / 156).
`_enemy_live` (battle struct: species +0, HP +1,
level +14, max HP +15, attack +17, defense +19) is
the reader to trust.

### The attempts (all from the checkpoint)

- **Attempt 1:** Sing landed (counter 6), Strength
  156→96 (inside the ≤69 bound), Ultra #1 broke —
  then the menu wedge. Abandoned.
- **Attempt 2:** Sing, Strength 156→98, Ultra #1
  broke — same wedge. Abandoned.
- **Attempt 3 (kept):** Sing, Strength 156→98
  (58 damage), Ultra #1 broke (the bird woke during
  the throw turn), re-Sing, **Ultra #2 caught** at
  98/156 — its summary page still reads STATUS/SLP.
  Lapras took **zero damage in all three attempts**
  (Sing landed first every time). Kept-line ball
  spend: 2 (18 left).

Verification: dex 117 → **118** in RAM at the catch
and at close-out. Zapdos L50: HP 98/156, Atk 95 /
Def 101 / Spd 106 / Spc 134, [THUNDERSHOCK,
DRILL PECK], OT VLAD 25522 — filed **box 3 slot
18**. Party restored to the leg-5 five; chain head
healed at Fuchsia Pokécenter.

### Money trail (to the yen)

¥27,060 → Ultra ×20 −24,000 → Super Potion ×2
−1,400 → **¥1,660 final**. Nothing sold, no
trainer battles fought, no Elite Four.

### Port

run_real.py gained `catch_zapdos` (the proven line:
settle → engage → Sing / bound-gated Strength /
careful throws, throw-only if the singer faints) +
`release_held_buttons`, `_enemy_live`,
`_gen1_damage_bound`, `_strength_bounds_live`,
`_fight_cursor`, `_throw_one_careful`. The port was
**replayed from the checkpoint and reproduced the
catch** — same line, 2 balls, dex 118. The probe
driver's Super-Potion branch never fired live
(Lapras was never scratched) and was NOT ported.
Suite **254/254** (+4 tests: the damage bound on
the live numbers, the battle-struct offsets, the
button release).

### Chain head and remainder

**Chain head: `probe174/s4-final.state`, sha256
`35dcce547ff7be3d7ad8c3c4ac345e6de23404412ece602bb5190211e5f04020`**
— Fuchsia Pokécenter, dex **118**, ¥1,660, Ultra
×18, party Lapras 60 / Blastoise 97 / Pidgeot 36 /
Oddish 12 (Cut) / Voltorb 16 (Flash), all healed;
Zapdos in box 3 slot 18; current box 3.

Remainder (6, all gated): Tauros + Scyther (Safari
round 4 = fresh authorisation; Scyther alternatively
5,500 Game Corner coins), Porygon (9,999 coins);
fenced — Articuno, Moltres, Mewtwo. Fences held all
leg: no other legendary engaged, no Safari, no Game
Corner, no TM/HM teaches, no stat items, Master
Ball never thrown.

## 36. Post-game leg 8 (probe175, 2026-11-22): THE GAME CORNER — slots ground honestly to 9,999 twice, Scyther + Porygon redeemed — dex 118 → 120

Vlad's decision (2026-11-22): "Game Corner next —
grind the slots for Scyther (5,500c) and Porygon
(9,999c)". Both prizes are now owned. The leg's real
subject turned out to be the slot engine itself,
read from pret/pokered before a single coin was bet.

### Prices and free coins (verified from data first)

`data/events/prizes.asm` (Red): vendor 2 sells
DRATINI 2,800 / **SCYTHER 5,500** / **PORYGON
9,999**; `prize_mon_levels.asm`: Scyther L25,
Porygon L26. Buying the 15,499 coins outright would
cost ≈¥310,000 (¥1,000 per 50); the chain held
¥1,660. Free coins, all verified in the scripts:
NPC handouts — Fishing Guru +10, Clerk2 +20,
Gentleman +20 = 50. Hidden floor coins: 12 spots
totalling 260 nominal — one spot, (11,7), is
labelled COIN+40 but the engine's `.bcd40` branch
is unreachable (a typo routes it to `.bcd20`), so
it pays 20; and the (12,15) spot (+10) is
**shadowed**: machine hidden-event 12 sits on the
identical tile and the scan takes the first match,
so that coin is unobtainable in retail. Real free
total = 230 hidden + 50 NPC = 280, plus the one
authorised seed purchase (50c for ¥1,000) =
**330 coins, ¥660 left**. Collection mechanics
worth keeping: hidden events match the tile IN
FRONT of the player, and floor tiles are walkable,
so a "face" press steps onto the coin instead of
turning — the working pattern is a step-approach
(arrive at the stance by stepping toward the
target, so facing comes from the step itself).

### The slot engine (why the grind works)

`engine/slots/slot_machine.asm`, read in full:

- Every spin, `SlotMachine_SetFlags` rolls the
  outcome class: ~82% of spins get flags=0 and
  **cannot win** (if a line forms, wheel 3 is
  scrolled away); ~17.6% get CAN_WIN or
  CAN_WIN_WITH_7_OR_BAR (wheel 3 is scrolled
  until a line completes, rejecting 7/BAR lines
  unless in 7/BAR mode). A 1/256 roll sets
  `wSlotMachineAllowMatchesCounter` = 60: CAN_WIN
  then stays on until 60 small (8/15) wins have
  been paid — the "window".
- Payouts are fixed per symbol, bet-independent:
  7 = 300, BAR = 100, cherry = 8, the rest 15.
  Always bet 3 anyway: five lines are checked and
  wheel 2's early-stop rule actively hunts a
  wheel-1/wheel-2 line pair during its slip, so a
  flagged spin converts to a paid win ~always.
- One machine per visit is "lucky"
  (`wLuckySlotHiddenEventIndex`, re-rolled on map
  entry, readable in RAM): identical win rate,
  better big-win mix (7/BAR mode 5/256 vs 2/256).
  Its stance can be NPC-blocked — the Gentleman
  stands on (17,13), the only stance for machine
  (18,13); the driver falls back to another
  machine.
- Driver shape: bet (cursor defaults to ×3),
  then press-until-resolved — the 20-frame intro
  animation eats early A presses, so wheel stops
  keep pressing until "One more go?" renders.
  Per-spin log samples `wSlotMachineFlags` and
  the allow-counter right after the bet lands.

### The cap — the leg's central discovery

**`wPlayerCoins` is 2-byte BCD: the Coin Case caps
at 9,999.** The first grind reached the cap zone
and then produced three consecutive "flat" chunks
(6,600 spins, +76 net) that looked like an EV
collapse. The per-spin log gave it away: balance
9,995 → 9,999 → 9,999, and clipped wins surfacing
as impossible payouts (3, 6, 7, 9…). Wins above
the cap are destroyed while losses subtract in
full, so a balance pinned at the cap bleeds.
Consequences: holding 15,499 coins is impossible;
Porygon (9,999) must be redeemed from a full case,
and any mid-leg redemption must leave a bankroll,
because a ~256-spin expected wait for the first
window trigger will bust a thin one (demonstrated:
the first Scyther redemption, banked on a side
branch at 5,512 → 12 coins left, busted in 4
spins). Kept-line sequence, in order:

1. Grind 330 → **5,512** (2,946 spins).
2. (Side branch: redeemed Scyther, busted at 0 —
   discarded; the redemption driver it proved was
   replayed for both prizes on the kept line.)
3. Grind on into the cap zone (the balance first
   touches 9,999 inside chunk s6d; 11,346 spins
   cumulative by the s6e checkpoint, balance
   9,969 — the cap-pinned tail is inside that
   count).
4. Redeem **SCYTHER** 5,500 → 4,469 left (party
   slot 6), dex 119.
5. Grind 4,469 → **9,999** (6,382 more spins).
6. Redeem **PORYGON** 9,999 → 0 (party full; filed
   box 3), dex **120**.

### Totals (coin conservation is exact)

17,728 kept-line spins; starting 330 + net won
**15,169** = 5,500 + 9,999 redeemed, 0 left.
Overall +0.86 coins/spin — dragged down by the
~6,600 cap-pinned spins; productive chunks ran
+1.4 to +3.2/spin (the 300-spin measurement
sample that justified committing: +3.15/spin,
89/300 wins). Across all sessions: 27.3% of spins
paid, 45 window triggers, clean payout histogram
8×1,918 / 15×1,951 / 100×111 / 300×21.

### Redemption driver lessons (both ported)

- The prize menu races a blind A-press: the intro
  text consumes it and the cursor resets to item
  0 — the first debug run bought a DRATINI into
  the nickname screen. The ported flow uses
  strict phase waits keyed on screen text and
  confirms the cursor is stable before choosing.
- GivePokemon runs BEFORE the coin subtraction,
  and its nickname YesNo must be steered to NO;
  coins drop only when it returns.
- After the menu, the menu-top WRAM byte is stale:
  a ride-out loop keyed on it never saw the menu
  as closed, kept pressing A, re-triggered the
  vendor and bought a second Dratini (2,800c,
  discarded branch). The ported ride-out caps its
  presses. Slot-session close has the same stale-
  byte trap; it verifies by movement instead.

### Port and chain head

run_real.py gained the Game Corner section:
`player_coins`, `SLOT_MACHINE_CELLS` /
`SLOT_UNPLAYABLE`, `slot_machine_stance`,
`lucky_slot_index`, `slots_open_session`,
`slots_play_spins`, `slots_close_session`,
`redeem_prize_mon` — plus the module's missing
`_face` definition (the probes had monkey-patched
it since probe168). The port was **replayed live**
from the collection state: session opened on the
lucky machine, 60 spins (330 → 589), clean close.
Suite: +8 tests (BCD decode incl. the 9,999 cap,
machine table, stances, lucky read).

**Chain head: `probe175/s10-final.state`, sha256
`a69a2c09d53c6d565d9b920dc2bd00efbc6e686c07f7cdae05bba662079fe932`**
— Celadon Pokécenter, dex **120**, ¥660, coins 0,
party Lapras 60 / Blastoise 97 / Pidgeot 36 /
Oddish 12 (Cut) / Voltorb 16 (Flash) / **Scyther
25**; **Porygon 26 in box 3**; current box 3 (now
full at 20). Money trail for the whole leg:
¥1,660 → −¥1,000 (the single seed purchase) →
**¥660**; no item sales, no other yen spent.
Fences held: no prize TMs bought (coins went to
the two Pokémon only), no TM teaches, no stat
items, no Safari, no trades, Master Ball never
thrown, Articuno/Moltres/Mewtwo untouched.

Remainder (4, all gated): Tauros (Safari round 4
= fresh authorisation; it has no other route);
fenced — Articuno, Moltres, Mewtwo.

## 37. Post-game leg 9 (probe176, 2026-11-22): Safari round 4 — the hunt was beaten by a sterile grass pair, not by Tauros — dex 120 → 120

Vlad's authorisation: **"Authorise Safari round 4 —
Tauros, the last open species"** — up to 6 entries
(¥500 each), unbaited throws only, stop the moment
Tauros is caught. Start state: probe175's head
(Celadon Pokécenter, dex 120, ¥660, box 3 FULL and
current).

**Tables verified from pokered before hunting.**
Tauros appears in exactly two Safari tables: **West
slot 9 (11/256 ≈ 4.3% per encounter), L26**, and
**North slot 10 (3/256 ≈ 1.2%), L28**; Center and
East have none. West wins on rate even after transit
cost (the ring transit leaves ~222 of 500 steps;
North gets fewer steps at a quarter of the rate).
Engine math (also from source): Tauros catch rate
45, Speed at L26 ≈ 62–70 → the Safari flee roll
b = 2×Speed ≈ 124–140, i.e. **~50% flee chance after
every throw**; a Safari Ball at full HP catches
**~6%** of the time (gates 46/256 × ~86/256), so a
sighting is worth **~11%** overall. The lifetime
0-for-4 coming in was a ~63%-likely outcome — an
ordinary drought, not a freak one.

**Funding (no Elite Four needed).** Box switched
3 → 6 (empty) at the Fuchsia PC first — §30's
full-box lesson applied before, not after. Sales of
re-buyable stock at exact pokered half-prices:
Full Heal ×2 +¥600, Super Potion ×2 +¥700, Ultra
Ball ×2 of 18 +¥1,200 → **¥660 → ¥3,160**, covering
all six fees with no E4 run. Endurance stock kept:
Ultra Ball ×16.

**Entry 1 — the transit lottery.** The ported
`_sz_nav` replanner failed the Center→West transit
immediately ("nav to West failed") and the entry
burned out: fee spent, zero encounters. Diagnosis
(instrumented, probe176/dbg_nav2): the replanner is
a lottery on the ring — ledge/fence lines the
SAFARI grid marks walkable poison its blocked set
one cell at a time until no plan survives (one run
died in North at (38,12), 222 steps left). The
direct Center→West edge is sealed in practice
(one-way ledge country); only the ring works. Fix
that held: **recorded-route replay** — a successful
traversal recorded as a 279-cell path and replayed
press-for-press with per-cell verification arrives
at West (17,20) with exactly 222 steps left, 0
failures.

**Entries 2–6 — five fees spent pacing a dead
pair.** Every entry transited cleanly by replay,
then paced the West pair `_safari_grass_pair`
returns — **(17,20)/(17,21)**, the pair nearest the
anchor — until the step budget ended. Result across
all five: **zero encounters logged, zero Tauros
sightings, zero balls thrown, balls 30/30 every
time.** The post-mortem (a counting wrapper over
every battle call) split the entry in two: the
transit produced battles normally (5 in one test
entry: Rhyhorn, Nidoran-M ×2, Exeggcute, Venonat),
while **120 pacing steps on the West pair produced
ZERO battles**. At the nominal ~11.7% per-step
rate, five zero-encounter entries are a ~0.4%
event; zero encounters at all is the explanation:
**the pair is sterile.** The encounter check reads
the tile at the bottom-right of the player's
half-block; (17,20) is the West field's last grass
column, so the checked tile sits off-grass. An
empirical lawn scan (scratch entries, discarded
lines) proved the field itself is fine: pair
(10,20) → 7 battles in 40 steps (incl. a Tauros,
fled after throws); pair (13,22) → 10 in 60; the
new ported pick (15,20) → 6 in 60 (incl. another
Tauros). All scratch sightings were on discarded
lines and do not count. This also re-diagnoses
round 3 (§34): its West segment paced the same
sterile pair — its 11 spent balls were all Center
throws, and its zero Tauros needs no routing
explanation beyond this one.

**Round 4 result: 6/6 entries used, Tauros 0
sightings / 0 balls / not caught. Dex stays 120.**
Lifetime Tauros tally unchanged: **4 sightings /
4 balls / 0 catches** (rounds 1–3). Money trail:
¥660 → sales +¥2,500 → ¥3,160 → fees −¥3,000 →
**¥160**. No E4 run, no sales beyond the three
stacks, no battles fought. Media: none — there was
no canonical sighting to shoot. (Bookkeeping note:
debug scripts sharing the stage's persist-on-settle
wiring twice appended scratch records to
hunt4_log.json and once zeroed its summaries; the
file was rebuilt to its canonical content — 6 entry
summaries, 0 records — attested by the stage logs
s2.log/s2b.log.)

**Ported to run_real.py.** (1) `_safari_grass_pair`
gained the **live-pair rule**: pairs whose BOTH
cells have grass to the east and the south are
preferred (the checked tile then stays in grass),
anchor-nearest as before, unfiltered fallback when
no live pair exists. New picks: West ((15,20),
(16,20)) — live-verified in the lawn scan above;
Center ((11,22),(12,22)), sharing a cell with the
pair rounds 1–3 hunted successfully; East
((4,12),(5,12)); North ((20,30),(21,30)).
(2) `SAFARI_WEST_ROUTE` (the 279 recorded cells) +
`_safari_replay_west_route(emu, ex, seen)` — the
deterministic ring transit; live-verified from the
funded state with the stock settle: arrives
(219,17,20), 222 steps left. +3 tests (sterile-pair
regression, live pairs in every area, route
continuity). **Suite: 265/265.**

**Chain head: `probe176/s3-final.state`, sha256
`563d59a6e5621b91f3f4548a337fcb269272caab1ac6bb31a3444dbc95076959`**
— Fuchsia Pokécenter, dex **120**, ¥160, party
Lapras 60 / Blastoise 97 / Pidgeot 36 / Oddish 12
(Cut) / Voltorb 16 (Flash) / Scyther 25; **current
box 6 (empty, left current deliberately — the
safer default; box 3 remains full at 20/20)**;
census 106 stored + 6 party. Fences held: no coin
spending, no TM/HM teaches, no stat items, Master
Ball never thrown, Articuno/Moltres/Mewtwo
untouched.

Remainder (4, all gated): **Tauros** — a round 5
is Vlad's fresh call, but it would run with the
two defects fixed: a live pair (~15% battles/step
in scans) and a deterministic transit (~270 paced
steps/entry → ~1.7 sightings/entry at the 11/256
slot → ~11% per sighting → roughly 70% for a
6-entry round); fenced — Articuno, Moltres,
Mewtwo.

## 38. Post-game leg 10 (probe177, 2026-11-22): Safari round 5 — TAUROS CAUGHT on the fixed machinery — dex 120 → 121

Vlad's authorisation: **"Authorise Safari round 5 —
first hunt with fixed machinery (~70% over 6
entries)"** — up to 6 entries (¥500 each), unbaited
throws only, Tauros only, stop the moment it is
caught. Start state: probe176's head (Fuchsia
Pokécenter, dex 120, ¥160, box 6 empty and current).

**Funding (sales only, no Elite Four).** The S0
census found the bag's only sellable stack was
Ultra Ball ×16 — everything else is HMs, key items
or the fenced CARBOS, and PC storage is TMs + key
items. Ultra ×5 sold at the Fuchsia Mart at the
exact pokered half (¥600 each) → **¥160 → ¥3,160**,
covering all six fees; Ultra ×11 kept. Money
trail for the leg: ¥3,160 → entry fees −¥1,000
(2 entries) → **¥2,160**. ¥2,000 of the authorised
envelope was never spent.

**Sanity gate (the round-4 lesson, applied).**
Entry 1 ran alone before the rest were committed.
The ported machinery reproduced §37's verification
figures exactly: `_safari_replay_west_route`
arrived at West (17,20) with **222 of 500 steps
left**, and pacing the live pair (15,20)/(16,20)
produced **19 battles in 214 paced steps** (~1 per
11 steps — the lawn-scan rate, counted by wrapping
`hunt_battle`, since the engaged-battle log does
not record fled dupes). One Tauros sighting: one
unbaited ball, fled — the ordinary ~11%-per-
sighting game. Gate passed; entries 2–6 committed.

**Entry 2 — caught on the approach.** Before
pacing even began (pacing counters 0), a Tauros
hit during the West approach — the replay's tail
or the two-cell walk west from (17,20) to the pair
crosses West grass, and the hunt settle engages
transit battles under the same policy. **L26**
(the West table, not North's L28), first unbaited
ball: **CAUGHT.** Filed box 6 slot 0 (OT 25522,
exp 21970). The hunt stopped immediately, per the
authorisation; entries 3–6 were never bought.

**Round 5 result: 2 of 6 entries used, Tauros
2 sightings / 2 balls / 1 catch. Dex 120 → 121.**
Round totals across both entries: 55 battles
(transit + pacing). Lifetime Tauros tally, closed:
**6 sightings / 6 balls / 1 catch** (rounds 1–5;
round 4 contributed no canonical sightings).
Every Safari-obtainable species is now owned.

**Port: none required — deliberately.** The leg
ran entirely on §37's ported machinery
(`_safari_replay_west_route`, the live-pair rule)
and validated it end-to-end under paid conditions:
the 222-step arrival reproduced to the step, and
the live pair produced battles at the scan rate.
The stage glue (the two-cell walk west from the
replay's end cell to the pair, the pacing-battle
counter) stays probe-side in probe177. Suite
unchanged: **265/265**.

**Chain head: `probe177/s3-final.state`, sha256
`6f5f0ec16c40d0931d14854fc22cf1ff95e477e30fde49a9eb07f8f8e21cd4b2`**
— Fuchsia Pokécenter, dex **121**, ¥2,160, party
unchanged (Lapras 60 / Blastoise 97 / Pidgeot 36 /
Oddish 12 (Cut) / Voltorb 16 (Flash) / Scyther
25); current box 6 now holds the Tauros (1/20);
census 107 stored + 6 party. Fences held: no coin
spending, no TM/HM teaches, no stat items, Master
Ball never thrown, Articuno/Moltres/Mewtwo
untouched.

Remainder (3, ALL fenced — the dex programme is
otherwise complete at 121 of the 124 solo-Red
ceiling): **Articuno** (Seafoam B4F, never
entered), **Moltres** (Victory Road, "leave it
alone" 2026-11-11), **Mewtwo** (Cerulean Cave
B1F). Any of the three moves only on Vlad's
explicit revisit. Queued next project (Vlad,
2026-11-18): revise the accumulated code into
named, command-callable side quests — scope is
his to set; do not start unprompted.

## 39. Post-game leg 11 (probe178, 2026-11-22): THE FENCED THREE — Articuno, Moltres, Mewtwo — dex 121 → 124, THE CEILING

Vlad's revisit, verbatim, in reply to the leg-10
report: **"Go grab those remaining Pokemon!"** —
plus, two minutes later, **"Can you record battling
and catching them?"** The fence lifted for exactly
the three named targets; the Master Ball fence
stayed (the order named the Pokémon, not the ball —
it has still never been thrown). Per target: the
Zapdos discipline (checkpoint at the stance, Sing →
bound-gated chip → Ultras, max 3 attempts from the
checkpoint, every attempt documented), a frame
recorder on every attempt (probe178/recorder.py:
tick-wrapping sampler, PIL GIF), and the kept
attempt's clip saved per legendary.

**Funding first.** Start ¥2,160 / Ultra ×11 is not
three catch-rate-3 fights. The planned single E4
run first aborted twice inside Lorelei with zero
payouts: **Snorlax crosses L55→56 mid-Lorelei and
its HYPER BEAM learn prompt wedges the league
ride** — after the decline, a YES/NO-class window
(MAX=1) stays open and the ride's guard refuses
blind A presses. De-fuse, at the coordinator layer
(the league driver untouched): pre-level Snorlax
55→56 at the Mansion with the prompt-aware grinder
(Hyper Beam DECLINED, moveset audited unchanged);
its learnset ends at 56, so no prompt can fire in
the gauntlet. The run then won clean: ¥660 →
**¥30,459** (+¥29,799 payouts), Lapras to L62.
Restock: Ultra ×30 total, Revive ×2, Full Heal ×2,
¥3,459 left. Money trail for the leg: 2,160 →
−1,500 (one Revive, Indigo lobby) → 660 → +29,799
(E4) → 30,459 → −27,000 (mart) → 3,459 → +2,000
(a Victory Road trainer the storyline had never
fought, met in transit) → **¥5,459** at the end.
Balls: 30 → 24 (Articuno) → 22 (Moltres) → 19
(Mewtwo).

**Machinery traps (new, all paid for once):**
- The Executor's planner rides (`ex._walk_to`,
  `_ride_battling` to a non-adjacent map, the
  journey BFS inside `world.journey`) can spin at
  99% CPU indefinitely with this lineage's boot
  states (the R23 passage from Fuchsia, the
  Cerulean ride twice). Deterministic walkers
  (`_walk_fighting`, `_surf_walk_to`, the VR
  helpers, probe-side walk178/press_walk) did every
  leg instead. `_ride_battling` still works for
  short doorstep rides (Pokécenter entries).
- The world model's warp tables are NOT the ROM's:
  Seafoam's model warps are offset/wrong (e.g. a
  phantom B1F (7,8)); the ROM `def_warp_events`
  lists are engine truth and cross-check cleanly
  against live landings. The model's `tiles`
  (sampled bottom-left) also differ from the live
  front tile at some shores (R24 (5,19): sample
  $32, live $52 — boarding refused; (5,16) live
  $32 — boarded).
- Seafoam is a warp-web, not a ladder shaft:
  one-way CAVERN pair-collision terraces
  ($20/$41/$2A/$21 vs $05 on land, $14 vs $05 on
  water) split every floor into pockets joined
  only by ladder pairs and dungeon-warp holes
  (1F (17,6)/(24,6), B1F (18,6)/(23,6), B2F
  (19,6)/(22,6), B3F (3,16)/(6,16) — the hole
  coords live in each floor's SCRIPT, not its
  warp list). B4F has exactly three standable
  boarding shores: (23,5) and (7,3) ($15 tiles)
  and the stairs cell (7,11).
- **`IsSurfingAllowed` (ROM)**: on Seafoam B4F,
  boarding at the stairs coords (7,11) is refused
  ("The current is too fast!") until BOTH B3F
  boulder events are set (2512/2513). The
  storyline's cascade had only done the 1F/B1F/
  B2F pairs — B3F's two hole boulders were never
  pushed. Leg 11 pushed them: boulder 1 left ×3
  (corridor), boulder 2 straight down into
  (3,16); boulder 4 north ×2 into the pocket to
  open boulder 3's north stance, then boulder 3
  down/left/left/down into (6,16). Both flags
  verified in RAM before the approach.
- Cerulean Cave B1F is reached by probe169-S14b's
  hand route: 1F (25,9) board → surf west to
  (11,14) → land (11,13) → press_walk to the
  (3,11) ladder → 2F west → (1,3) down → walk the
  $20/$18 platform tiles only → (0,7) → (0,6) →
  B1F. (The direct floor route is walled by the
  pair rule; 1F's west pocket opens to the
  entrance room only in the surf graph's south,
  and its north cluster is $20-floored.)
- Mewtwo selection-failure lesson (ported fix):
  when the faster enemy moves first and the
  active mon faints before executing, the move
  helper reports failure; the original driver
  returned 'stuck' on the spot. See the port.

**Articuno** (Seafoam B4F (6,1), stance (6,2),
L50, Peck/Ice Beam). Travel: Fuchsia → surf_to
R19/R20 → west door → the east shaft down
(1F east → B1F (25,3) → hole (23,6) → B2F east →
(25,3) → B3F (25,3) → (25,4) → B4F east (25,4)) →
dock (23,5) into the east basin for the arrival
state, then (after the boulders) the west basin
via the stairs shore. **Caught attempt 1**: Sing
(4 tries: PP 15→11), one Strength chip 165→109
(worst-case crit bound 128 < 165), 6 Ultras,
caught asleep at 109/165. Dex **122**. Clip:
probe178/media/articuno-fight.gif (585 frames).

**Moltres** (Victory Road 2F (11,5), stance
(11,6), L50, Peck/Fire Spin). Travel: fly
Viridian → R22 gate → R23 passage (badge
corridor + the surf stretch) → VR 1F switch
pushes → 2F switch 1 → gate 1 → east to (23,7)
→ 3F top-band switch ride → drop (2,0) → 2F
north room → stance. (The (5,5) boulder seals
the west column at (5,3) if pushed north twice —
a trap; the room is only entered via the 3F
loop. The chamber's south cells (10,7)/(11,7)
are pair-walled from row 8.) **Caught attempt
1**: chips to 36/153 (a crit inside the proven
bound: crit ≤146 < 153), wake, re-Sing, 2 Ultras,
caught asleep at 36/153. Lapras 267→217. Dex
**123**. Clip: moltres-fight.gif (341 frames).

**Mewtwo** (Cerulean Cave B1F (27,13), stance
(27,14), L70 — wild moveset Swift / Psychic /
Barrier / Recover: the L1 Disable is replaced
by Recover at L70 in the initial-moves build).
Travel: VR exit via victory_road's second half
(hole drop, switch 2, NE pocket door) → fly
Cerulean → heal → the river entry (street →
Route 24 west bank (5,16), the one live-$32
shore → surf the river south → the west channel
→ the (4,11) door) → S14b's ladder route to B1F
→ _surf_walk_to across B1F to the platform.
Attempts: the stage's fixed boot line wedged
three times at the wake turn (Lapras, at ~91 HP
after two Psychics, fainted to the wake-turn
Psychic before its selected Sing could execute;
the helper's failure then wedged the driver) —
the ported sel_fails fix rides such turns out,
and per-attempt boot-settle variation (the
encounter RNG stream is frame-sensitive) gave
fresh lines. **Caught attempt 2**: Sing t1,
chip 239→188, wake, re-Sing (slp 7), chip
188→140→89 across two sleeps (Recover-aware
cap 2/sleep honoured), 3 Ultras, caught asleep
at 89/239; Lapras ended 135/267, never fainted.
Dex **124 — the solo-Red ceiling**. Clip:
mewtwo-fight.gif (726 frames).

**Port**: `catch_static_legendary` +
`_chip_bounds_live` in run_real.py (the probe178
driver, generalised from catch_zapdos, which
stays byte-identical; the sel_fails ride-out is
the one behavioural change, documented in the
docstring). Tests: +3 (TestChipBoundsLive) —
suite **268/268**.

**Chain head: `probe178/s7-final.state`, sha256
`b21f983cd1e6b165d86c34831aca40abe0bd9e5a9033453b62307d53c392f2fc`**
— Cerulean City Pokécenter doorstep, healed,
dex **124**, ¥5,459, Ultra ×19, Revive ×2, Full
Heal ×2; party Lapras 62 / Blastoise 97 /
Pidgeot 36 / Snorlax 56 / Arcanine 53 /
Dragonite 55. The three legendaries sit
together in box 6 (Mewtwo slot 0, Moltres slot
1, Articuno slot 2; Zapdos remains in box 3).
Census: 124 owned of the 124 solo-Red ceiling;
the 27 structurally unobtainable species are
listed in leg2-remaining.md for the record.

Fences held to the end: Master Ball never
thrown in the entire run; no TM teaches; Rare
Candy / HP Up / Carbos unspent; no Safari or
Game Corner this leg. **The post-game dex
programme is COMPLETE: 124/124.** Queued next
project (Vlad, 2026-11-18): revise the
accumulated code into named, command-callable
side quests — scope is his to set; do not start
unprompted.

## 40. The side-quest refactor (probe179, 2026-11-23): the leg machinery revised into named, command-callable quests — Vlad's 2026-11-18 design, go-ahead 2026-11-23

**What shipped.** `quests.py`: a registry of 15 named quests, each a
self-contained action with a declared argument schema, RAM-verified
preconditions (a structured refusal — quest, precondition, reason —
with nothing moved), execution by composition of the ported
`run_real.py` primitives, and RAM-verified postconditions. A quest
ends `ok` / `failed` (it ran; the postcondition does not hold) /
`refused` (it never ran). Two invocation surfaces:

1. **CLI** — `python3 quests.py --list`; `python3 quests.py --state
   work.state [--out done.state] <quest> [args]`. Exit codes mirror
   the outcome (0/1/2); a refused quest never writes the state file,
   a failed one does (it may honestly have spent money or moved).
2. **Live redirect** — `directives.py` accepts
   `{"quest": "<name>", "args": {...}}` beside the goal/action
   forms, with the same exactly-once consumption, pause-queueing and
   audit treatment; `play_full_game.Ctx.execute_quest` is the host
   endpoint and maps quest outcomes onto the audit vocabulary
   (ok → `executed`, refused → `rejected` with the reason, failed →
   `failed`). A host without `execute_quest` rejects quest
   directives loudly in the audit rather than dropping them.

**Additive ports into `run_real.py`** (the refactor's consolidation,
nothing rewritten): the post-Hall-of-Fame text-verified PC layer
from the probe168/172 lineage (`pc_open_bills`, `pc_open_items`,
`pc_close`, `pc_deposit_mon`, `pc_withdraw_mon`, `pc_swap_mon`,
`pc_change_box`, `pc_withdraw_item`, `pc_deposit_item`) — the stock
PC flows misfire on any post-League save, which is most of what the
quests run against — and `_mart_sell_qty`, `_mart_sell_stack`
parameterised by quantity.

**Data** is parsed from the pret/pokered checkout (the
`agent/dex_audit.py` source): species/trades/prizes via the ledger,
plus learnsets (evos_moves), item ids, wild tables, mart stocks and
prices parsed in `quests.Data`. Data-dependent quests refuse
cleanly when no checkout is found; heal/travel/box_switch do not
need it.

**The catalogue**: `dex_audit` (read-only), `heal`, `travel`,
`fund_e4`, `grind`, `catch_wild`, `catch_static`, `safari_hunt`,
`game_corner`, `trade`, `evolve_stone`, `revive_fossil`, `buy`,
`sell`, `box_switch`. Policy baked in from the legs: Safari throws
are unbaited-only (the A/B verdict); grind declines every move
replacement (free-slot auto-learns are simulated from the learnset
and audited, not hidden); `fund_e4` refuses when a party member's
next learnset level falls within a ±4-level guard window — the §39
Snorlax/Hyper Beam wedge, detected before the gauntlet instead of
inside it — and requires a full party of six (the §31 attrition
lesson); `catch_wild` checks active-box headroom before hunting
(the §30 full-box lesson) and rotates pacing pairs when one
produces no encounters (the §37 sterile-pair lesson, applied
generically: pairs are ranked by modal-tile score and a pair that
yields nothing in 50 paces is abandoned); `catch_static` saves its
own pre-engagement checkpoint and retries ≤3 attempts from it,
restoring the checkpoint after a failed series so the returned
state is clean.

**Smokes** (probe179, all on copies of the canonical
`probe178/s7-final.state`; the original was never mutated):

| Smoke | Result |
|---|---|
| `dex_audit` | ok — 124/124 owned, 0 obtainable missing; Flareon/Vaporeon reported as choice-locked/unchosen |
| `travel` Cerulean → Fuchsia → Cerulean | ok both ways, RAM map verified (after the settle fix below) |
| `heal` | ok — party full HP at Cerulean |
| `fund_e4` (1 run) | **failed, honestly reported** — Champion blackout from the pristine state (×3, deterministic in outcome: banked ¥28,823, halved to ¥14,411); see the correction note below |
| `catch_static mewtwo` | refused `[owned]` — already owned, encounter consumed |
| `safari_hunt tauros` | refused `[owned]` |
| `game_corner scyther` | refused `[owned]` |

The travel smoke caught a real bug the legs knew and the quest
layer had to relearn: a state saved immediately after a flight
carries held-input residue that eats `fly_to`'s start-menu press
(Fuchsia → Cerulean failed cold, passed after
`release_held_buttons` + settle). `quests.fly()` now releases and
settles before every `fly_to`.

**Correction (fund_e4 — the first report of this smoke was
wrong).** The refactor's initial commit reported fund_e4 as
"ok — ¥5,459 → ¥34,033 (net +28,574), home healed". That result
never existed on disk: it was taken from a background-process
completion summary instead of the smoke's own log, and the log
says the opposite. The verified record, from the probe179 logs
themselves (six attempts total): from the pristine final state
the run **blacks out at the Champion three times out of three**
(the four members always fall — ¥5,459 → ¥28,823 banked — then
the Champion's purse is lost and the blackout halves the money
to ¥14,411; the battle driver's switch policy oscillates
against the Champion's Alakazam while it Recovers, the same
marginal matchup the storyline's cold replay lost). From the
post-blackout state (party levelled by the failed attempts) the
gauntlet completed **once in three** (¥14,411 → ¥44,210, the
exact full payout) — and that first completion exposed a second
defect: the quest then **hung for 23 minutes** in its trip home,
because the post-Hall-of-Fame landing state's `fly_to` misfires
and the fallback cross-map ride spins (the §34 post-HoF hang,
reproduced in-process). The quest layer is now hardened against
both: a checkpoint is saved after every completed gauntlet
(`quest-checkpoints/fund_e4-run<N>.state`, so banked money can
never be lost to a later hang), a fainted Fly carrier is revived
from the bag when possible and otherwise refuses the trip
explicitly, all home rides are timeboxed (`_timeboxed`, SIGALRM;
a hang degrades to a `failed` outcome with the banked money
named), the cross-map ride fallback is gone, and the
home-and-healed postcondition is verified before `ok` is
reported. Re-smokes of the hardened quest: a blackout reported
cleanly (¥14,411 → ¥18,887, state saved), and a completed
gauntlet (¥18,887 → ¥47,186) whose trip home failed bounded and
honest with the checkpoint intact — because `fly_to` itself
**refuses post-Hall-of-Fame landing states** (verified fresh:
`travel` and `heal` from the banked state refuse `[travel]`
in ~2s, no hang, no state written). Root-causing `fly_to` on
that state class is open driver work; §34's precedent is that
leg-stage code flew such a state home from a fresh process.
**(Both defects root-caused and fixed in §41: the refusal was
a leftover POKéDEX menu session baked into the banked state,
and the Champion wall was a switch-policy cycle. `fund_e4`
now stands at 5/5 from the pristine save.)**
Net assessment: the quest machinery is correct — every outcome
above was reported truthfully with its money trail — but as a
money engine `fund_e4` is **unreliable with this party**: the
Champion fight is the wall, and the trip home from a win
currently ends at the banked checkpoint, not at a Pokécenter.
**(Superseded by §41.)**

**Honest limits.**
- `catch_static` does not travel between maps: the bespoke
  descents (Seafoam's B3F boulder pushes, the Victory Road loop,
  the Cerulean Cave ladder route) remain leg work. The quest owns
  verification, checkpointing, the catch and the retries from the
  stance on the target's own map. Item-ball statics are refused.
- `catch_wild` hunts grass habitats only (surf/fishing-only
  species refuse with that reason). Its live catch path was not
  smoke-run: on the complete save every grass species is owned,
  and the smoke plan judged a duplicate catch pointless — the
  machinery is the legs' ported careful-catch + pacing, and the
  refusal paths are what the smokes prove.
- `game_corner` redeems vendor-2 prizes only (Dratini/Scyther/
  Porygon — the §36-proven vendor); vendor-1 prizes refuse as
  unproven rather than guessing a stance.
- `trade`: 4 of 9 Red trades were proven live in the legs
  (Mr. Mime, Farfetch'd, Jynx, Lickitung); the other five are
  encoded from pokered and ride the same `_do_trade_live`, but
  their rooms are unproven paths.
- `sell` is restricted to the Fuchsia/Saffron clerk stances
  (proven); `buy` at Celadon floor marts relies on journey
  warp-chaining and is unverified live. `grind` is Mansion-only.
  The `fund_e4` guard window (±4 levels) is a heuristic: a
  bystander member has never gained more in one gauntlet, and a
  refusal names the member, the level and the move so the call
  is the player's.
- `fund_e4` reliability (measured, see the correction note
  above): with the final save's party the gauntlet completes
  roughly one run in three — the Champion matchup is marginal
  and the battle driver's switch policy is the weak point, not
  the quest composition — and after a win, `fly_to` refuses
  the post-Hall-of-Fame landing state, so the quest ends at
  its banked checkpoint with a `failed` "trip home" detail
  rather than at a Pokécenter. A failed (blackout) run still
  nets money (banked payouts survive the halving), and no run
  can hang or lose banked money any more. The lobby Revive
  top-up is best-effort (it fired in one of six smokes).
  **(This bullet is superseded by §41: both driver defects
  are fixed and the measured record is now 5/5 complete
  runs from the pristine save.)**

**Tests**: suite 303/303 (268 existing + 35 in
`tests/test_quests.py`: registry integrity, argument validation,
CLI parsing, data parsers against the checkout, the channel's
quest form — executed / rejected / host-without-quests /
args-not-object / queued-while-paused — and the fund_e4 hang
fix: `_timeboxed` trip/passthrough and the `_fly_carrier`
lookup).

**The engineering arc is closed**: storyline (§§1–28), post-game
dex programme (§§29–39, 124/124), and now the refactor (§40). What
remains genuinely open is unchanged from §39: a single-process
power-on-to-credits soak of `play_full_game.py` has still never
been run, and the in-process phase-retry spin at OaksLab is still
a known defect. Both are runner concerns, not quest concerns.

## 41. The fund_e4 driver fixes (probe180, 2026-11-23): the switch cycle and the leftover menu — Vlad's decision, both closed

§40 left `fund_e4` correct but unreliable for two driver-level
reasons. Vlad's call (2026-11-23): "Fix the two driver issues
so fund_e4 is dependable". Both were root-caused from the
probe179 artifacts before any code moved, and the pre-fix
failure was reproduced once more from a pristine copy
(baseline: Champion BLACKOUT, ¥28,823 → ¥14,411, quest
FAILED — §40's record exactly).

**Root cause 1 — the Champion switch cycle.** The baseline's
own log tells it precisely. Arcanine, the designated Alakazam
answer, engages and Bites it 143 → 72 → 41 (T3–T5), then
faints. From T6 the fight is a pure switch cycle: Snorlax's
rule says "switch to Lapras", Lapras's rule says "switch to
Snorlax" (132 ↔ 19 for 70 turns), Blastoise and even Pidgeot
get rotated in by the fallback pick — and **no rule ever
attacks**, because in `_league_menu_move`'s champion branch
every non-Arcanine member's Alakazam rule is "switch to
Arcanine, else X", and the else-targets point at each other
in a cycle (Lapras → Snorlax → Lapras; Blastoise → Snorlax).
Every switch hands Alakazam a free turn: it hits the
incoming mon and Recovers off the rare chip (it sat at 41 HP
— one Body Slam from losing — while Snorlax's rule kept
ordering a switch). `_league_guard_switch` could not break
it: it only checks the target is alive, and every cyclic
target was. The party bled out to the turn cap without
dealing net damage.

**Fix 1 (two layers, both in `run_real.py`).**
(a) *Acyclic fallbacks, scoped to the Alakazam matchup:*
Lapras → Arcanine, else Snorlax, else Sing/Surf (attack);
Snorlax → Arcanine, else **commit** (Rest when low, else
Body Slam — Snorlax is the fallback answer: Body Slam
against Alakazam's paper Defence is the best remaining
damage in the party); Blastoise → Arcanine, else Snorlax,
else Hydro Pump/Water Gun. The fallback graph is now a
funnel with Snorlax as the terminal attacker, not a cycle.
Arcanine remains the first answer whenever it stands, so
the storyline's winning line is untouched, as are
Lorelei → Lance (their branches did not change).
(b) *A general anti-oscillation guard:* `_LeagueFS.track`
now keeps a per-enemy-instance switch streak (`sw_count`,
`sw_base_hp` — reset when the enemy changes or its HP drops
materially below the streak's base, i.e. when switching has
drawn blood). In `_league_decide`, a fourth consecutive
no-progress switch against the same enemy is converted to
an attack with the active mon's strongest PP'd damaging
move. This is a policy invariant, not a Champion script:
switching three times without denting the opponent is
pathological in any fight. In the proof runs below the
guard never had to fire — layer (a) fixed the actual
fight — it stands as the net for any other cycle of the
same shape (it is unit-tested directly).

**Root cause 2 — `fly_to` vs post-Hall-of-Fame landing
states.** The §40 framing ("fly_to refuses post-HoF landing
states") was a symptom, not the mechanism. The banked
post-gauntlet checkpoint **boots into the POKéDEX contents
screen**: the checkpoint was saved under the Hall of Fame
sequence with the dex menu session still live, and a PyBoy
save state resumes it verbatim (screen-verified at boot,
no presses). `fly_to` pressed START — eaten by the open
dex — then waited for `wTopMenuItemY == 2`; that byte
(0xCC24) is persistent WRAM set by whatever menu ran last,
and the dex leaves it at 3, so the gate failed in ~2s on a
perfectly flyable state. The canonical save flies because
no menu is live at its boot (the byte is stale there too —
8 — but START genuinely opens the menu and rewrites it).
§34's fresh-process precedent worked because leg-stage code
habitually B-backs out of whatever is open before driving
menus (`_close_menus`, the pc168 hygiene); `fly_to` never
had that step.

**Fix 2 (`fly_to`, `run_real.py`).** The START-menu gate is
now acquired, not assumed: a new `_start_menu_showing`
proves the menu by its tilemap text (ITEM + OPTION
co-occur only on the start menu), and `fly_to` first
B-closes whatever session is live — one B can also land ON
the start menu when the leftover was opened from it — and
presses START only from a clean field, verifying by screen
text after each step. The stale-byte gate is gone from the
acquisition path (the party-menu gate downstream keeps its
byte check: that menu genuinely opens from a proven start
menu and writes the byte fresh). `quests.fly` needed no
change; fund_e4's trip-home failure text no longer names
the fixed limitation.

**The dependability record (probe180, pristine copies of
`probe178/s7-final.state`, fixed code):**

| Run | Outcome | Money | Champion fight |
|---|---|---|---|
| 1 | ok — complete, home healed at Fuchsia | ¥5,459 → ¥35,258 (+29,799) | 14 turns |
| 2 | ok | ¥5,459 → ¥35,258 (+29,799) | 11 turns |
| 3 | ok | ¥5,459 → ¥35,258 (+29,799) | 9 turns |
| 4 | ok | ¥5,459 → ¥35,258 (+29,799) | 13 turns |
| 5 | ok | ¥5,459 → ¥35,258 (+29,799) | 42 turns |

**5/5 complete runs, every one the exact full payout, every
one home and healed** — against §40's 0/3 from the same
pristine state (and the one pre-fix reproduction above).
Lorelei → Lance banked their ¥28,823 in every run, as
before: no regression in the first four fights. The
identical money trails are the payout table being fixed,
not identical replays — the Champion fights took different
lines (9–42 turns). Honest limit: all five runs share the
CLI's deterministic boot lineage from the one canonical
save, so this proves the quest dependable *on this save and
party*, which is the claim §40 needed; it is not a proof
about arbitrary parties, and the matchup still costs real
HP (run 1's Lapras fainted in the winning fight — corridor
care and the lobby heal absorb that, as designed).

**Re-smokes.** `travel` from the banked post-gauntlet state:
ok (was REFUSED [travel]). `heal` from the same state: ok —
flew to Fuchsia and healed (was REFUSED [travel]). Refusal
trio unchanged: `catch_static mewtwo`, `safari_hunt
tauros`, `game_corner scyther` all refuse `[owned]`, exit 2,
no state written. Canonical save never mutated (sha256
`b21f983c…` re-verified after all runs).

**Tests:** 313/313 (303 + 10 new in
`tests/test_run_real_helpers.py`: the acyclic Alakazam
fallbacks incl. Snorlax's commit/Rest and the both-down
terminals, the streak bookkeeping resets, the
fourth-switch conversion, and `_start_menu_showing`'s
markers against a fake tilemap — the dex contents screen
is not a start menu).

**Still open (unchanged, runner concerns):** the
single-process power-on-to-credits soak of
`play_full_game.py` and the in-process phase-retry spin at
OaksLab. The §40 fund_e4 items are closed.
**(The soak ran as probe181 — see §42: 10 of 34 phases
completed with tightenings; it walls at the Silph grind.
The single-process question is answered for the
unmodified runner — it dies in Mt. Moon — and remains
open for the tightened one.)**

## 42. The full-game soak (probe181, 2026-11-23): 10 of 34 phases, and the Silph wall

Vlad's order: "Run the full soak — get the real number."
Protocol: `play_full_game.py` fresh from power-on,
`--supervisor off`, checkpoints + `progress.log` as the
record; on a stop, recover by fresh-process `--resume`
from the last good checkpoint (the proven path). Mid-soak,
Vlad widened the brief: small isolated blockers could be
tightened in place (suite kept green throughout, 313/313),
with the unmodified runner's record kept separate below.
ROM hygiene mattered from the first minute: attempt 1
pointed at the shared `pokered.gbc`, whose battery RAM
holds a completed save, so the title menu offered
CONTINUE and `boot_and_intro` face-planted in 9 s — an
environment defect, not a runner one. All later attempts
ran on a byte-identical clean copy.

**The unmodified runner's record (attempts 2–4, before
any tightening).** Attempt 2 cleared intro/starter/
boulder, then stalled forever in Mt. Moon: rounds end in
battle by construction, `take_fossil_scene` could not
settle a pending battle, and the B2F ladder it needed
sits behind the fossil chamber — a true deadlock (killed
at T+17 m 41 s, 269 rounds). Attempt 3, with the fossil
scene settled, cleared cascade and died at vermilion:
cascade leaves the player inside Cerulean Gym, outside
`_ph_vermilion`'s eastward trigger set, and every
bridging round was refused by the validator. Attempt 4
died at vermilion again, deeper in (see tightenings
3–5). No unmodified attempt passed phase 5.

**The completed portion (with tightenings, per-phase
wall times from `progress.log`, successful attempts):**

| phase | wall | notes |
|---|---|---|
| 01 intro | 3.6 s | |
| 02 starter | 3.5 s | |
| 03 boulder | 88.7 s | |
| 04 cascade | 256.1 s | fossil scene settled (T1) |
| 05 vermilion | 179.8 s | T2–T5 |
| 06 rock-tunnel | 680.5 s | T6 detour + traverse retries |
| 07 celadon | 866.6 s | T7 shopping/swap/evolve fixes; grind 413 s of it |
| 08 hideout | 300.6 s | unmodified |
| 09 tower | 491.4 s | T8 triage/Marowak/bag fixes |
| 10 gates | 12.9 s | T9 house exit |
| 11 silph | — | **not completed** (see below) |

Sum of successful phase walls, phases 1–10: **2,883.7 s
≈ 48 min**. Phases 12–34 were never reached, so there is
no honest power-on-to-credits number yet; anyone quoting
one is extrapolating. Frame counts: `progress.log`
records per-phase WALL time only; PyBoy's
`emu.pb.frame_count` exists but the runner does not log
it (noted for the future recorded run Vlad intends to
ask for).

**Silph — the wall.** With T10–T12 in, the phase runs
~9–16 min per attempt and dies inside `silph_grind`,
every time, across a dozen attempts. The layers, in the
order they were found: the Card Key room is a pad-only
component (its only exit is the (9,15) pad to 9F) and
`silph_grind` called `cab_to` from inside it; a sweep
whiteout respawned the player at Saffron and the next
`cab_to` raised `KeyError('SaffronCity')` out of the
floor table; and underneath both, an arithmetic wall —
the grind's gates (Blastoise 52, Arcanine 38) were
calibrated on the probe lineage, whose Blastoise entered
Silph near Lv48 carrying a real Water move. The runner's
Blastoise arrives at Lv44 with **Water Gun / Bubble /
Tail Whip / Withdraw** (its Bite was lost to the opening
loop's move replacement; HM03 Surf was Vlad's call for
Lapras). It cannot one-shot Silph's trainers, faints
mid-sweep (2F and 7F whiteouts, Selfdestruct chains),
and the swept floors pay only ~13k XP: a fully swept
building took it 44 → 46. A route-pool top-up (R8/R10/
R12N, the Arcanine section's own machinery) plus a gate
lowered to 48 still died in the R8 leg at Lv47. Teaching
it TM11 BubbleBeam from the bag would change the fight
math, but TM teaching is Vlad's call, not the soak's —
**the grind's gate and the Blastoise moveset are the two
decisions this soak hands back.** Until one of them
moves, phases 11–34 are unmeasured beyond silph_rival's
doorstep.

**Tightenings (all in `run_real.py` unless noted; each
root-caused live before it landed; suite 313/313 after
every one):**
- T1 `take_fossil_scene`: settle a pending battle at
  entry; verify the fossil from the far side of its tile
  (an off-map blackout respawn had produced a false OK).
- T2 `play_full_game._ph_vermilion`: Cerulean Gym added
  to the eastward trigger set.
- T3 `_ride_to` returns True only when arrival is not
  mid-battle; `catch_oddish_and_teach_cut`'s grass walk
  retries with battles settled by `_BattleDriver` (the
  stock policy wedges on trainer fights — the probe132
  party-screen trap), factored out as `_walk_to_settled`.
- T4 `_cut_tree_at_gym`: the positioning walk itself
  cuts the tree via the executor's BFS when the Cut
  capability is live; the scene now accepts standing in
  the gap as success.
- T5 `catch_diglett` hunts only Lv19+ Diglett (Dig is
  learned at 19; the Lv18 catch left the Surge line
  with Scratch/Growl and the party blacked out);
  `beat_surge` prefers a Dig-knowing Diglett.
- T6 Rock Tunnel: `_flash_detour` — the catching detour
  the storyline ran by hand (probes 143/144) that no
  runner stage wired: dex 4 → 10 (Route 11 Spearow/
  Ekans/Drowzee, Route 6 Pidgey, Route 2 Rattata/Weedle;
  tables verified in pokered), a money-gated Gambler
  funding sweep on Route 11, heals, and `collect_flash`
  approached via a Viridian hop-chain (a warm-executor
  journey from Route 2 picks an unservable east-strip
  leg and re-plans it forever — the in-process spin,
  caught live). Plus `_catch_any` clearing dialogs in
  its pacing loop (a patrolling Bug Catcher's post-battle
  text froze hunts solid), `collect_flash` stance retries
  (a wandering youngster parks on the (2,4) stance),
  the traverse resupply rebalanced (Repels 2 / Potions
  8), a heal-and-restock traverse retry loop (beaten
  trainers stay beaten), and the leg-5 blackout
  false-warp hardened (the south exit lands at Route 10
  (8,53); a blackout respawn lands at (11,20)).
- T7 Celadon: Growlithe approached via the Underground
  hop (its own ride dies in Saffron's gatehouse);
  `pc_swap` before the heal (heal exits the building and
  PC walks fail from the doorstep) with the deposit
  falling back Nidoran-F → Ekans; shopping reordered —
  drink + Fire Stone first, 2F resupply best-effort (the
  storyline arrived with ¥8,820, the runner with ¥4,661);
  `buy_vending_drink` presses A through its intro text;
  the stone exit floor-chained; `evolve_with_stone`
  closes the bag menu after the RAM-verified evolution
  (left open, it ate every later ride's presses);
  `beat_erika`'s phantom `ex.prepare_battle_party()`
  replaced with the `_arrange_front` it names.
- T8 Tower: `_tower_triage` (Potion/Super Potion the
  lead between floors — the leg never used its stock);
  4F/6F trainers split per-trainer with triage between;
  the Marowak moved BEFORE the 6F Channelers (their
  approaches cross the (10,16) trigger and the fleeing
  navigator re-armed it into a party-grinding loop);
  the Diglett line arranged as the Marowak failover
  (Arcanine eats super-effective Ground); the spent
  Lift Key deposited at Lavender when the bag is at
  19+ stacks (the mandatory Rare Candy fills it to 20
  and Fuji's Flute then cannot be given); `_tower_stairs`
  gained an explore_nav fallback.
- T9 `saffron_gates` steps back out of Mr. Psychic's
  house (the phase verifies Saffron City; the port left
  the player at the gift stance).
- T10 Silph: `silph_grind` pads out of the Card Key
  room to 9F before its first cab ride.
- T11 `_silph_cab_to` returns False (not KeyError) when
  the player is off the Silph floor table; both grind
  loops re-enter the building after a whiteout respawn.
- T12 Grind gates: Blastoise 52 → 48 with a route-pool
  top-up (R8/R10/R12N) — **insufficient and flagged**:
  the staged grind still ended at Lv47 in the R8 leg.
  The sweep calls in the grind now run `max_rounds=1`
  so the nurse check fires after every segment.

**What the soak proves.** The runner's phase chain is
real: ten phases, four badges, back-to-back in the
runner's own terms, every one RAM-verified, including
two legs (vermilion, rock-tunnel) that needed five and
six tightenings respectively. The checkpoint/resume
protocol absorbed everything thrown at it — phase
failures, a KeyError, two silent native process deaths
(~10 min into long emulations, no traceback), and one
service restart — without a corrupted state. **What it
does not prove:** anything about phases 12–34, the three
hand-written Fly glue phases among them; a full-run
wall time; or single-process reliability — the completed
portion took ten processes (one fresh boot + nine
resumes), and the unmodified runner's single-process
record stands at "dies in Mt. Moon."

## 43. Soak continuation: the runner finished (2026-11-24)

Vlad's two calls on the §42 Silph wall, both executed as
given: (1) teach the runner's Blastoise TM11 BubbleBeam;
(2) revert the silph gate to Blastoise 52 / Arcanine 38
and redesign the grind properly. The run then went
11 -> 34 to the credits. **RUN COMPLETE: all 34 phases
verified**, final state Pallet Town (5,6), 8 badges,
money 107,943, Hall of Fame room reached and screenshotted
(`probe181/run5b/hall-of-fame.png`,
`checkpoints/34-elite-four.state`).

### The teach (authorised, runner lineage only)

`teach_tm_replace` + idempotent `teach_bubblebeam` in
run_real.py. Live-verified on a copy of the 10-gates
checkpoint before any run used it: Blastoise
[130 Skull Bash, 39 Tail Whip, 145 Bubble, 55 Water Gun]
-> [130, 39, **61 BubbleBeam**, 55] (Bubble strictly
dominated: 20 pw vs 65, same type/accuracy; learnset
verified in pokered data). TM11 1 -> 0; every other party
block byte-identical. The canonical probe178 save was
never touched. No other TM was taught anywhere in the
run; bag-space moves were deposits/sales of untaught
items only.

### The grind redesign (inside the silph phase)

A full Silph sweep pays ~13k XP and Gen 1 trainers never
respawn, so the XP had to come from renewable pools open
before Silph. `_silph_pregrind` (run_real.py), inserted
after the Card Key prologue, gates checked at the old
ratified values (52/38, comment cites Vlad's decision):
Lavender anchor -> Blastoise Route 8 trainers (cap 51)
-> Arcanine R10/R12N trainers -> **the Route 12 Snorlax
woken and beaten with Blastoise leading** (event 1167;
the storyline's catch-or-KO call belonged to the probe
lineage and was already spent there) -> Arcanine R12S/R13
trainers -> Arcanine R13-grass wild top-up -> Blastoise
R13/R14/R15 trainers (cap 51) -> Blastoise R13-grass wild
top-up to 52 -> heal, park in Saffron. Machinery:
per-leg heal+retry-once else SKIP-logged, wild top-ups
prompt-aware (DECLINE all; Hydro Pump declined at 52),
moveset audit after every level-up, order-PP heal gate,
spin guard. Rehearsal catches worth keeping: a stale Cut
belief (fixed by `_walk_with_recut`), Route 15's west
grass pocket is tile-disconnected (7 of 10 R15 trainers
unreachable from it; absorbed by the R13 top-up by
design), and a Ditto PP-war that the order-PP gate now
trips on. **Measured cost, staged rehearsal: ~4,532 s
including ~650 s of one failed attempt; clean path
~65-70 min.** Gates met exactly: Blastoise 52, Arcanine
38, money 62,413 at the park.

**Salvage disclosure.** The first live attempt (run5)
was killed ~35 min in by a platform service restart,
mid-pre-grind, with no phase checkpoint. Rather than
re-grind ~65 min, the silph phase was resumed from the
rehearsal's verified post-grind state (same lineage,
same code, gates met), repositioned to Saffron as
run5b/start2.state. Inside run5b the pre-grind re-pass
no-ops, so the grind's cost enters the total below from
the rehearsal measurement, not from a phase wall. The
same restart killed one later runner instance and two
diagnosis traces; checkpoints on disk were never lost.

### Silph itself (nine fixes, one root cause)

The phase then took ~13 more hours of diagnosis across
nine fixes; eight were lineage divergences (exit helper,
Saffron-side park, true 3F door cell, DFS retry wrapper,
forced 3F sweep, rival-scene approach order, nurse-first
rival restructure, bag room for the Master Ball via a
sale at a 20-stack bag). The root cause of the churn:
inside `_silph_dfs`, a sight-trigger battle eats the
step it interrupts, and the walker recorded that edge as
blocked - one poisoned critical edge made the DFS
exhaust a floor and report false "unreachable" for
~20 min at a time. `probe_step` now snapshots a battle
signature (money + party HP) and retries battle-eaten
steps. Silph wall (winning attempt): 772.1 s, Master
Ball acquired (never thrown, as everywhere in this
programme).

### Phases 12-34: the lineage divergences, compactly

Every phase passed; almost every one needed the same
class of repair - the port assumed the probe lineage's
party/bag/box, and the runner's differs. Sabrina: a
`_gym_step` name collision (the Viridian definition
shadowed Saffron's; renamed `_viridian_gym_step`), TM46
refused at a 20-stack bag (deposit fallback), and a
Disable stalemate - Slowbro Disabled Arcanine's Bite,
its only other move Roar always fails in trainer
battles, and Gen 1's switch submenu was not being
confirmed; the battle driver now falls back to a switch
when every ranked move is rejected and confirms switches
by species change. Fuchsia: bag-assert generalised
(deposit TM24 too). Lapras-surf: deposit-species
fallback (the runner has no Nidoran-M spare). Super-rod:
voucher early-return skipped the bag-room step; deposit
list gained TM28. Dratini: wrapper unpacked a tuple from
a bool return. Fly-journey glue: the Seafoam return
crossing was rebuilt segment by segment against live
tiles (one-way ledge on B1F, a wall at B1F (10,3), the
x9-column basin connector, B2F x6 detour, B3F row-6
route) and its exit rewritten to mirror seafoam_crossing's
proven Surf exit. Snorlax-journey: map-name fix
(RockTunnelPokecenter), Repel stock-up (the tunnel gates
on one), stance approached from the Celadon side (the
body blocks the corridor), and a sleeper swap - which
needed a **box shuffle** because box 1 was full (20).
Snorlax catch: `snorlax_catch` generalised - sleeper
preference Sleep Powder -> Sing -> Hypnosis (the
runner's Oddish knows no Sleep Powder and cannot learn
it without a forbidden replacement; a boxed Exeggcute
with Hypnosis did the job), chip fallback Bubble ->
Water Gun **capped at exactly one chip** (a second
Water Gun KO'd the first trial Snorlax at Lv62 crit
range), Great Balls stocked to 10 first. Fly-house: the
wrapper performs the route's documented bag-room duty
(deposit item 0x2A - **the Helix Fossil**, mislabelled
Moon Stone in my first draft and corrected; it is never
used by the run and route22_prep deposits it anyway).
Teach-fly: the R16 gate crossing made explicit (west
yard -> gate -> east yard -> verified Cut), Pidgey
withdrawn via the same box shuffle. Prep-grind: Card
Key deposited first (dead weight after Silph; the
17-stack assert then holds). R22 rival: the policy
assumed probe movesets - it sleep-locked itself on an
Oddish with no Sleep Powder and spammed an Ember the
runner's Arcanine never learned (~30 phantom picks to
the turn cap); all branches are now moveset-aware
(Ember->Bite fallback, Hydro Pump gated on known,
per-active Water pick BubbleBeam > Water Gun > Bubble).
The win is narrow (Blastoise fainted, Arcanine 5 HP).
League-grind: a Mansion Ditto that Transforms into the
grinder and sleep-stalls past the 60 s fight cap killed
two attempts at Lv46/Lv31; the abort is now recoverable
inside the grind (flee and grind on - it fired once in
the winning attempt, at Lv38). League-assemble: the
grind ends inside the Mansion, where Fly is refused -
the wrapper steps out first (retrying around wild
encounters that race the door), and league_assemble
itself now walks the last step from the plateau entrance
into the lobby; stock-up spent exactly 45,400 as
designed.

**League learn-table disclosure.** `league_grind`
applies the probe programme's own pre-written learn
plans from the winning §28 line, and the runner followed
them: Lapras - Sing accepted over Water Gun (16), Body
Slam over Growl (25), Ice Beam over Body Slam (38), Mist
/ Confuse Ray / Hydro Pump declined; Snorlax - Body Slam
appended into a free slot (35), Double-Edge over
Headbutt (48), Harden declined. These are the ported
programme's fixed design, not new choices made during
this run, but they are move replacements beyond the
TM11 teach's letter and are recorded here for Vlad's
visibility. Final League movesets are in the phase-34
evidence below.

### The Elite Four: Agatha was a policy bug, not levels

Three pre-fix attempts all blacked out at Agatha. Root
cause, traced: the league policy's anti-Ghost plan for
Blastoise is Hydro Pump under a pump cap, filler Water
Gun. The runner's Blastoise knows no Hydro Pump, so the
decide guard substituted its strongest PP'd damaging
move **by raw power** - Skull Bash (100, Normal),
which is **immune** against Ghosts; and Snorlax's
direct Body Slam plan looped Rest/Body Slam against a
Haunter for 50+ turns (also immune). Lapras alone cannot
carry five Ghosts/Poisons. Fixes (all in `_league_decide`
/ `_LeagueSnap`): the snapshot now carries enemy types;
the PP-guard substitution ranks by **effective** power
and never picks an immune move (phantom Hydro Pump ->
BubbleBeam, exactly the authorised teach paying off);
a new immunity guard rewrites any directly-returned
immune damaging move the same way, else switches; the
Agatha Blastoise filler is moveset-aware (BubbleBeam >
Water Gun). Post-fix record: Agatha beaten on every
attempt. Lance cost Lapras (and usually Blastoise) each
time; the Champion fight aborted twice on a 120 s ride
timeout at sig (8,0,1) when the team entered half-dead,
and one trace lost it late (T23) - but with a healthy
entry the fight plays out: **the winning attempt took
the Champion with Snorlax as the last mon standing**
(75/232; Lapras 52, Blastoise 68, Arcanine 52, Oddish,
Voltorb all fainted), money 107,943, then Oak -> Hall of
Fame -> credits -> Pallet Town, verified.

Winning-attempt phase walls, phases 11-34 (s):
silph 772.1, sabrina 93.8, dojo 41.9, fuchsia 99.7,
lapras-surf 9.1, safari-hunt 214.1, teach-strength 1.3,
seafoam 65.4, mansion-blaine 62.9, super-rod 58.3,
dratini 715.9, fly-journey 68.9, bicycle 2.2,
snorlax-journey 39.6, snorlax 36.5, fly-house 8.7,
teach-fly 13.6, viridian-gym 21.7, r22-prep-grind 292.7,
r22-rival 21.6, victory-road 66.0, league-grind 1460.5,
league-assemble 82.6, elite-four 982.3. Sum: 5,231.4.

### The full-run number, honestly segmented

Phases 1-10 (§42 clean walls): 2,883.7 s. Silph
pre-grind (rehearsal measurement, incl. ~650 s waste):
4,532 s. Phases 11-34 (winning attempts): 5,231.4 s.
**Total: 12,647 s ~ 3 h 31 min** of emulator wall time,
power-on to credits (~3 h 20-25 min at the grind's clean
estimate). This excludes every failed attempt, all
diagnosis, and the restart deaths - run5b alone logged
17 RUN STOPPED events across ~28 launches, and the true
machine cost of the continuation was several times the
headline. What it proves: the ported programme, with the
tightenings above, plays a fresh Red cartridge start to
the Hall of Fame end-to-end with per-phase checkpoints
and no human input. What it does not prove: single-
process reliability (the winning stretch still needed
fresh-process resumes; the phase-34 win was the fourth
Elite Four attempt of its launch set), or pace - the
number is dominated by two grinds (Silph ~75 min,
League ~24 min) that exist because the gates were
calibrated on a different lineage's team.

## 44. The live intervention test (probe183, 2026-12-01): the gate bites, the channel steers, the one-shot executor cannot divert

Vlad's question (2026-12-01): "we need to test LLM
intervention in goal destination - or have you been doing
that yourself utilising the api to take it off the beaten
path? Also does the WebUI work?" The honest pre-test
record: the supervisor LLM ran live once (2026-11-05, 26
calls) and the runner defaults it off; the soak (§42) and
the finish (§43) were steered by Max at the process level
(briefs, code tightenings, resume choices), never through
the directive API; the channel itself had only CLI smokes
(§40) plus probe182's manual probe of the web surface
(page/frame/state served, Start worked, pause/resume
landed, a malformed goal rejected on schema). This test
(probe183, throwaway lineages only; canonical probe178
never touched) drives a live run through the same HTTP
surface an LLM would use - POST /control, POST
/directive, GET /state.json - and tries to divert it
mid-storyline with well-formed directives. Everything
below is from runA/runB progress logs and
directives-audit.jsonl, exactly-once.

### Baseline

runA: fresh boot, --web 8907, directives defaulting to
runA/directives.jsonl. intro 3.8 s, starter 3.6 s,
boulder 89.7 s (the soak's numbers, reproduced). All
injections below landed mid-cascade, with the agent
genuinely mid-phase (Route 3 / Mt. Moon), never at a
menu.

### The gate bites semantically (both refusals in ~1 s)

(a) `{"goal": {"target_map_name": "CinnabarIsland"}}`
from Viridian Forest -> audit `rejected`: **"no route
to CinnabarIsland without: fly, surf"** - validate_goal's
route/capability check against the live state, not a
schema failure. (b) `{"quest": "catch_static", "args":
{"species": "zapdos"}}` -> audit `rejected`: **"ZAPDOS
stands on PowerPlant; the player is on ViridianForest
(catch_static does not travel between maps)"** - the
quest's own RAM-checked precondition. Neither wrote any
state; the run was undisturbed. Found on the way in:
**the web door refused quest directives outright** -
WebProvider.directive only accepted 'goal'/'action'
keys, so (b) had to be appended to the channel file
directly. Fixed in this probe (the provider now accepts
'quest' too; test-pinned).

### The diversion: 0 for 4, all in the executor

Four well-formed travel goals, each ACCEPTED by the
validator and serviced within ~1-8 s at an opening-loop
round boundary, each then FAILED inside the one-shot
execution:

| # | From -> Goal | Outcome |
|---|---|---|
| 1 | Route 3 (11,6) -> PewterCity | failed 8 s: `executor: stuck: battle interrupted walk` |
| 2 | Route 3 -> PewterCity | failed 3 s: `executor: stuck: dialog interrupted walk` |
| 3 | MtMoonB2F -> Route3 | failed 3 s: `executor: stuck: battle interrupted walk` |
| 4 | ViridianForestNorthGate -> PalletTown | failed instantly: `executor: blocked: event/macro required, not movement` |

Partial movement was real (attempts 1-2 dragged the
agent from MtMoon1F (30,7) to (16,25), deep in the
cave's west half) but no attempt arrived. The mechanism
is not subtle: `Ctx.execute_goal` runs the goal through
ONE `Executor.run(max_goals=1)`, and the executor's
journey walk treats the first battle or dialog that
interrupts a walk segment as terminal "stuck" for that
call. The storyline survives the identical behaviour by
re-proposing the goal every round - in this same
cascade phase, ~116 storyline rounds ended
"stuck"/"step_limit" and **zero** ended complete, yet
the phase progresses by attrition (positions advance
between rounds; the solo Wartortle evolved and climbed
Lv15 -> Lv27 during the test window). A one-shot
directive gets no re-proposals, so any journey long
enough to meet one wild battle or one NPC dialog fails.
The sim-seam test (`test_external_goal_walks_to_
viridian`) passes because the simulated world has no
battles to interrupt with. Resume after each failure
was immediate and clean at round level - rounds,
levels and map traversal continued, no crash, no
corruption - but cascade had not crossed its phase
boundary when the test was wound down (~19 min of phase
time vs 256 s in the soak; the failed diversions
repeatedly dragged the agent west and plausibly cost
minutes), so resumption is proven at round level, not
at phase-boundary level.

### Stop/pause tightening (shipped)

The probe182 wart - Stop acknowledged by the web
control while the run played on - was structural: the
web stop flag was checked only at phase boundaries
(Runner.run) and while paused at a service point
(channel.stop_check), and a directive stop likewise
waited for the next service point, which inside an
atomic leg phase can be ten-plus minutes away. The
smallest general fix, shipped here:

- `DirectiveChannel.peek_pending()` /
  `pending_controls()` - a non-consuming read of
  complete lines past the offset, folding pending
  actions into a (stop, paused) pair. service() remains
  the only consumer.
- `PyBoyEmulator.frame_hook` - an optional callable
  invoked every 16 frames from tick(); None for every
  other driver (run_real, quests CLI), which tick
  exactly as before.
- `Ctx._directive_frame_hook` - installed on the
  runner's emulator; peeks ~4x/s; a pending stop raises
  DirectiveStop (the Runner's existing clean halt:
  stopped.state saved, resumable), a pending pause
  blocks inside the hook (emulation frozen, viewer
  still serving) until a resume or stop is appended.
  The hook stands down while the channel itself is
  executing a goal/quest directive (`channel.executing`)
  - that directive finishes, then service() handles the
  stop/pause in file order.

Measured on runB (post-fix code, started from the soak
lineage's 05-vermilion checkpoint at the atomic
rock-tunnel phase, --web 8908): pause POSTed 22:59:20 ->
"DIRECTIVE pause - holding mid-phase" logged the same
second, agent pinned at Route 11 (24,2) across 10 s of
state samples; resume POSTed 22:59:34 -> "continuing
mid-phase" the same second; stop POSTed 22:59:42.50 ->
"RUN HALTED by directive stop ... state saved" stamped
22:59:42. **Stop latency inside an atomic leg phase:
~1 s or less, against minutes-to-phase-end before.**
One honest wart of the peek design: hook-enforced
actions are not consumed or audited by the halting
process (runB ended with no audit file; the three
action lines still pending at offset 0). Exactly-once
is preserved - a resume in the same run dir consumes
them in order, and the stop will re-halt it at the
first service point - so rotate the channel file when
resuming from stopped.state. Enforcement is immediate;
the audit for hook-enforced actions is deferred.

### Verdict: how steerable is the runner, really

- **Control plane (pause/resume/stop): steerable
  anywhere.** At service points by service(); inside
  any phase, atomic legs included, by the frame hook,
  at ~1 s latency.
- **The gate: trustworthy.** validate_goal and the
  quest preconditions refuse semantically (routes,
  capabilities, locations, ownership), with reasons,
  in ~1 s, writing nothing.
- **Redirection by goal: not dependable.** 0/4 live.
  The channel delivers and the validator judges, but
  the one-shot executor cannot finish a real journey
  through a world with battles in it. The fix
  direction is clear - bounded re-proposal inside
  execute_goal (re-run the validated goal while it
  still validates and the situation has changed,
  mirroring the opening loop's own discipline) - and
  was deliberately NOT built here: it changes the
  supervisor path's semantics, so it is Vlad's call,
  not a tightening.
- **Redirection by quest: untested live beyond the
  refusal.** Quests execute through run_real leg
  primitives (which fight through battles) rather than
  the executor's journey walk, so quest-shaped steering
  (heal, travel once Fly exists, catch_wild from a
  habitat) is the more plausible surface - a follow-up
  probe, not a claim.
- **Where things land:** goals/quests at phase
  boundaries everywhere, and between rounds in the
  opening loop (phases 1-4) and the Vermilion loop;
  atomic legs defer goal/quest directives to leg end.
  Stop/pause land anywhere via the frame hook.

**Tests**: suite 323/323 (313 + 10: PeekTests x3,
FrameHookTests x6, WebDoorTests quest acceptance x1).

## 45. Re-proposal fix: directive goals retry like the storyline (probe184, 2026-12-01)

Vlad's decision after §44 (diversion 0/4): teach `Ctx.execute_goal`
the storyline's own trick — re-propose — bounded and audited. Built
the same day; proven in probe184 (throwaway lineage; canonical
probe178 untouched, sha256 re-verified after).

### 45.1 Design

`Ctx.execute_goal` (play_full_game.py) was a single
`Executor.run(max_goals=1)`; the executor's journey walk treats the
first battle/dialog interruption as terminal "stuck", so every
diverted goal died on its first interruption. It is now a bounded
retry loop around that same single run:

1. **Satisfaction pre-check.** If RAM already shows the goal met
   (on the target map, and on the exact tile when `target_xy` is
   set), return success with 0 attempts. This converts §44 goal
   #4's misleading "blocked: event/macro required" — which fired
   because the executor could already see the agent standing on
   the target map — into the correct arrival verdict.
2. **Re-validate before every attempt.** `validate_goal` runs
   against live RAM ahead of each `Executor.run`. A refusal stops
   the loop at once with the validator's reason (a goal that became
   invalid, unreachable, or failure-suppressed mid-retry is never
   forced). The channel's own admission validation is unchanged.
3. **Fresh one-shot planner per attempt.** `_OneShotPlanner`
   latches after a single propose; a new instance is installed for
   every attempt and the previous planner is restored in a
   `finally`, exactly as the old code did once.
4. **Verdicts.** `goals_done >= 1` → success. `blocked` and any
   unrecognised status → terminal, no retry (blocked means "an
   event/macro, not movement" — retrying movement cannot fix it;
   the satisfaction check gets one last look first). Only `stuck`
   and `step_limit` retry — the interruption class.
5. **Settle + forgive between attempts.** After a retryable
   failure the loop waits for the emulator to be free
   (`emu.wait_free()`), re-checks satisfaction, then calls
   `memory.forgive(goal.key())` — mirroring `_opening_loop`, whose
   per-round forgive is precisely what keeps the validator's
   failure suppression (≥2 failures per goal key under an unchanged
   state signature) from rejecting the storyline's own retries.
   A pending stop in the channel aborts the loop between attempts
   so `service()` can halt the run.
6. **Blackout.** No special case: a blackout is an ordinary state
   change. The next attempt re-validates from the heal point and
   walks from there — the storyline's semantics verbatim.
7. **Audit.** Every attempt writes one JSONL record
   (`kind: "directive-attempt"`: goal key, target map, attempt
   number, executor verdict, detail) to the run's
   `directives-audit.jsonl`, alongside the channel's own outcome
   record, so a diverted goal's retry history is exactly-once and
   inspectable after the fact.

**Semantics fence.** The change is confined to `execute_goal`,
which only the directive/supervisor channel calls. The storyline
loop (`_opening_loop` and everything it drives) is untouched;
§45.3's opening-phase timings confirm the behaviour class is
unchanged.

### 45.2 The bound, and why

`GOAL_MAX_ATTEMPTS = 30`, `GOAL_NO_PROGRESS_LIMIT = 3` (module
constants, overridable per call). Sizing from §44's attrition data,
not a guess: the storyline's cascade phase needed ~116 executor
rounds for a journey containing two full Mt. Moon crossings plus a
gym campaign — journeys are consumed in chunks of interruption.
The longest single goal the channel can plausibly be handed (a
full Mt. Moon crossing, ~300 steps at cave encounter rates) burns
roughly 15–25 executor runs; 30 gives that journey headroom
without letting a hopeless goal run for the storyline's hundreds
of rounds. The no-progress rule is the real brake: an attempt that
ends on the exact tile it started (map + x + y) increments a
streak, any movement resets it, and 3 consecutive no-progress
attempts stop the goal with an honest failure — the situation is
demonstrably not changing. A goal that keeps moving may use its
full budget. Known limit, stated plainly: the fingerprint is tile
identity, not net approach, so an oscillating goal (pushed back
and forth between two tiles) would burn the whole budget before
failing — bounded (~minutes), never infinite.

### 45.3 Proof (probe184)

Same protocol as §44 — fresh boot, HTTP directives, mid-cascade
injection — on the fixed code. Two harness notes first, because
they shaped the runs:

- **The viewer's `/state.json` is not a passive read.**
  `PyBoyEmulator.read_state()` ticks the emulator (up to ~320
  frames) whenever it detects a warp, to settle coordinates — and
  the web server calls it from its HTTP thread, unsynchronised
  with the main thread. Polling it at 0.5–1 s wedged four of five
  polling-driven boots in probe184 (frozen frame, spinning CPU:
  once mid-boulder at Route2 (7,71); twice inside the intro, whose
  counted-not-sensed button cadence desyncs under interleaved
  ticks; once mid-Mt. Moon). This hazard pre-dates the fix (§44's
  runs polled gently and were lucky); the fix's code runs only on
  the main thread at service points and cannot cause it. runA
  below polled at 1 s only from the cascade onward; runF used
  **zero** state polls — progress.log + the audit file only — and
  ran clean. Future drivers should file-watch or poll sparingly;
  locking/guarding `read_state` is future work, deliberately not
  bundled into this fix.
- runA's Zapdos quest, appended seconds after the vermilion phase
  boundary, waited out the atomic rock-tunnel leg unserviced (the
  §44-documented deferral) and the run was halted first; the
  refusal was therefore re-checked in runF instead. An earlier
  runB attempt at the same re-check hit an *environment* refusal
  ("pokered checkout not found") — the driver ran as root without
  `POKERED_DIR`, and quest validation parses tables from the
  pokered checkout. Driver env fixed; not a product behaviour.

**Diversion 1 — PewterCity from Route 3 (runA).** Injected at
Route3 (11,6) mid-cascade — §44 goals #1/#2's exact staging.
**Executed: 10 attempts, 25.0 s.** Attempts 1–9 each ended
"stuck: battle interrupted walk" (§44's terminal failure, now
just an attempt), attempt 10 completed: *"executor: complete;
at PewterCity (18,31)"*. Storyline resumed and the cascade phase
crossed its boundary (OK, wall 236.2 s vs soak 256.1 s — with two
diversions inside it).

**Diversion 2 — Route3 from MtMoonB2F (runA).** Injected at
MtMoonB2F (32,14) — §44 goal #3's staging. **Executed: 3
attempts, 6.0 s** (2× stuck, then complete), arrived Route3
(57,4); the storyline was back inside Mt. Moon within seconds.

**Diversion 3 — PalletTown (runF).** §44 goal #4's target. The
at-the-gate staging was abandoned (the polling race above made
gate-watching drivers unreliable), so the goal was injected at
the cascade boundary and serviced from Route3 (14,5); the journey
itself traversed Viridian Forest southbound through the gate
map. **Executed: 2 attempts, 3.0 s.** Attempt 1 stuck on a battle
at its start tile; attempt 2's single run walked the whole
southbound journey uninterrupted (beaten ground: Route 3's
trainers were already defeated) and the executor itself reported
arrival via its already-at-destination verdict, confirmed in RAM
at PalletTown (5,6). The storyline's next round independently
placed the agent at Route1 (14,8) one second later, re-walking
north; cascade crossed its boundary (OK, wall 258.6 s, including
several Misty blackout-and-respawn cycles). Honest weighting:
this completion leaned on one uninterrupted run — the retry
loop's grinding is what diversions 1–2 prove (13 attempts through
repeated interruptions); diversion 3 proves the arrival-verdict
path and the resume.

**Attempts vs bound:** 10, 3, and 2 of 30. No goal came near the
cap; the no-progress rule never fired live (every attempt moved
or completed) — it is covered by unit tests instead.

### 45.4 Regression record

- **Refusals still refuse.** CinnabarIsland (runA, serviced at the
  vermilion boundary): rejected — *"no route to CinnabarIsland
  without: fly, surf"*, §44's reason verbatim. catch_static
  zapdos (runF, serviced during the vermilion phase): rejected —
  *"ZAPDOS stands on PowerPlant; the player is on VermilionGym
  (catch_static does not travel between maps)"* (player location
  differs from §44's ViridianForest only because the run had
  advanced further).
- **Opening phases in the soak timing class** (soak: intro 3.6 s,
  starter 3.5 s, boulder 88.7 s; §44: 3.8 / 3.6 / 89.7): runA
  3.7 / 3.4 / 107.5; runF 3.5 / 3.5 / 89.1. Cascade walls above.
  The storyline behaves as before.
- **Unit tests** (`ExecuteGoalRetryTests`, 7 new): success on a
  later attempt (with per-attempt audit records and the forgive
  cadence asserted); no-progress stops at exactly 3 attempts;
  attempt cap respected; mid-retry validator refusal stops after
  the attempt that invalidated the goal (attempt 2 never runs);
  `blocked` is terminal; already-satisfied goals execute zero
  attempts; a pending stop aborts between attempts. **Suite
  330/330** (323 + 7).

### 45.5 Residual gaps

- Quest-shaped steering remains untested live beyond refusals
  (unchanged from §44 — the plausible next probe).
- The no-progress fingerprint is tile identity, not net approach
  (§45.2) — an oscillating goal spends its full budget.
- Supervisor (LLM) proposals ride the same `execute_goal` path
  and inherit the fix, but no live supervisor run was repeated
  here.
- The viewer `read_state` warp-settle race (§45.3) is documented,
  not fixed.

## 46. Quest-shaped steering (probe185, 2026-12-01): quests steer too — with sharper edges than goals

§45.5's open item: quest directives had only ever been REFUSED
live (zapdos, twice). This probe injected quest directives into
live runs mid-storyline — travel, heal, catch_wild, plus one
deliberate refusal — and then chased the two failures offline
until each had a named mechanism. Two defects were small enough
to fix and pin in scope; the rest are named, not built. Three
live runs, all on throwaway copies (canonical probe178 state
untouched, hash re-verified after): runA resumed the soak
lineage at viridian-gym (Fuchsia, 7 badges, dex 31); runB and
runC are the post-fix re-proofs. File-watch discipline
throughout (the §45 hazard): no /state.json polling; two single
reads in runB are noted where they happened.

### 46.1 runA: one execution, one refusal-by-design, two failures

- **travel to Pewter City — EXECUTED.** Injected via POST 10 s
  after Start, mid-viridian-gym. Serviced at the phase boundary
  (viridian-gym OK, wall 21.7 s — the soak's own figure), audit
  outcome 13.0 s after injection: *"flew to PEWTER CITY"*,
  RAM-verified at PewterCity, money/dex unchanged. The quest
  surface's own Fly travel, not the goal executor.
- **heal — REJECTED, on genuine damage.** Injected during
  r22-prep-grind; serviced at the grind's end (wait 285.2 s —
  the atomic leg defers to leg end, per §44's service map).
  This run's post-grind checkpoint sits inside
  PokemonMansion1F with Arcanine at 138/168, so the staging was
  real. Outcome: *rejected — "Fly to FUCHSIA CITY failed"*.
  Mechanism in §46.2.
- **catch_wild pidgey (the deliberate refusal) — REFUSED.**
  Serviced at the post-rival boundary: *rejected [owned]
  "PIDGEY is already owned…"*, 17.0 s after injection. Quest
  refusals still bite post-§45.
- **catch_wild ditto, area "Route 23" — FAILED in ~1 s.**
  *"DITTO not caught on Route23 after 0 encounters (best slot
  19.9% L33)"*. Every declared precondition genuinely held
  (Ditto unowned; 11 balls; box 19/20; party and box evidence
  in this run's checkpoints). Mechanism in §46.2 — it is three
  stacked causes, none of them the preconditions.
- **Resumption.** After all three boundary services the
  storyline crossed victory-road (wall 66.7 s; soak class
  66.0 s) and the stop directive halted league-grind cleanly.
  Housekeeping note: after a halted run the viewer process
  serves on by design (*"run finished; viewer still serving"*)
  — a steering driver must terminate it itself (both re-proof
  drivers do; rc=-15 there is the viewer's, post-halt).

### 46.2 The two failures, root-caused offline

Replays ran on runA's own boundary checkpoints (29 = pre-heal,
30 = pre-catch), so every claim below is about the exact states
the live quests faced.

**Heal.** `go_pc`'s Fly path dies in `ensure_outdoors`: the
generic `_exit_building` assumes a south door mat and wanders
PokemonMansion1F from (9,26) to (9,19) — the stairs — without
ever leaving. The storyline's bespoke `rr._exit_mansion` exits
cleanly, and with the player outdoors every remaining step of
the quest succeeds (Fly to Fuchsia, ride, `heal_party` — all
replayed true). One missing dispatch in the quest layer.

**Ditto.** (1) `_pair_candidates` chose pacing pairs by the
modal-tile heuristic; Route 23's modal walkable tile is 35,
the road. Its grass — the PLATEAU tileset's encounter tile —
is 0x45 (read from the engine itself: `wGrassTile` is 82 on
OVERWORLD maps, 69 on Route 23; source
`data/tilesets/tileset_headers.asm`). Pacing on road tiles is
sterile: micro-pacing verified the player oscillates correctly
and 150+ paces produced zero encounters (Repel excluded —
`wRepelRemainingSteps` = 0). (2) The scan-order tiebreak
picked the far-north pairs (y≤6) from the south entry (7,139).
(3) Even fixed, Route 23's only grass (y44–69) sits in a middle
segment walled off by gatehouse warps from BOTH entries, and
`_walk_fighting` walks within a segment: from the Indigo entry
the fixed selector picks true grass pairs and the walk still
cannot move the player. Ditto on Route 23 belongs to
`route23_passage` leg machinery, not to a quest fix. A second
travel gap surfaced on the way: catch_wild abra @ Route 24
failed offline with *"could not reach habitat Route24"* —
`_go_map`'s `_GATEWAYS` table lists dungeon prefixes only, and
the generic ride cannot cross Route 23's segments from Indigo,
so ordinary routes have no Fly fallback. Named, not fixed.

### 46.3 The fixes (both trivial, both test-pinned)

- **`ensure_outdoors`** falls back to `rr._exit_mansion` when
  the generic exit leaves the player inside a PokemonMansion
  map (a no-op off 1F, so it can only help).
- **`_pair_candidates`** selects encounter ground properly:
  new `Data.grass_tile` parses `tileset_headers.asm` (the
  `wGrassTile` source); when the map's tileset has a grass
  tile and walkable pairs exist on it, only grass pairs
  qualify; ordering is by world-model BFS distance from the
  player's tile, and BFS-unreachable pairs are dropped when a
  reachable one exists. The modal heuristic remains the
  fallback (cave tilesets roll encounters on every step).
- Tests: `DataTests.test_grass_tiles`,
  `PairCandidateTests` (grass-only picks, nearest first,
  unreachable dropped, modal fallback),
  `EnsureOutdoorsTests` (Mansion fallback, no fallback
  elsewhere, already-outside). **Suite 337/337** (330 + 7).

### 46.4 Re-proofs: runB (heal) and runC (catch) — and the rewind

**runB.** Resumed runA's ckpt29 copy at r22-rival; the heal
directive was appended to the live channel before Start (the
web-manual gate holds all service points until Start). Serviced
at the first boundary and **EXECUTED in ~3 s**: *"party healed
at FuchsiaPokecenter"*, postcondition RAM-verified by the
quest. (The driver log's 201 s "wait" is gate time: the probe
driver's first Start POST used a wrong endpoint and was
answered `{'ok': False}`; the quest serviced within seconds of
the corrected Start. A probe-driver bug, recorded here so the
number is never misread as service latency.)

**runC.** Resumed the soak lineage's ckpt13-dojo (Saffron,
dex 17) at fuchsia; catch_wild mankey, area "Route 6",
appended pre-Start. **EXECUTED at the first boundary, 15.0 s
from Start**: *"MANKEY caught on Route6 (3 encounters, best
slot 9.8%)"*, dex 17→18 in the quest's own snap. Route 6's
grass is same-segment from the ride deposit — the shape of
habitat the quest machinery handles end-to-end.

**The rewind — this probe's sharpest finding.** In both
re-proofs the phase after the diversion failed its first
attempt *from the diversion's end position*, and the runner's
phase retry restored the phase-start checkpoint — the
PRE-DIVERSION state:

- runB: r22-rival is written for a Mansion start; from
  FuchsiaCity (19,28) its opening `_ride_or_cross` to the
  Cinnabar PC never landed (attempt 1 failed after 376 s;
  offline, the same ride from the reproduced post-heal state
  does not return within 200 s). Retry from the pre-heal
  checkpoint completed the phase in 17 s; victory-road
  crossed after it (68.4 s).
- runC: `_ph_fuchsia`'s first leg (`fuchsia_road`) bailed
  within a second from the catch's end position (Route 6).
  The retry restored the pre-catch checkpoint; the driver's
  stop then halted the retried timeline. `runC/stopped.state`
  is SaffronCity, **dex 17, MANKEY not owned** — the catch's
  only durable records are its audit row and quest log line.

So: **a diversion is only as durable as the next phase's first
attempt.** A failed attempt rewinds every diversion serviced
at that boundary. For runB's heal that was benign (the phase
re-heals on its own path); for runC's catch the specimen is
simply gone from the lineage. Mitigation direction, not built:
take a fresh phase-start checkpoint after servicing boundary
directives, so retries restore the post-diversion state.
(Channel footnote: the stop directive's shape is
`{"action": "stop"}`; two `{"control": "stop"}` lines posted
during runB were audited *malformed* and ignored — the channel
fails safe and says so.)

### 46.5 Goal-shaped vs quest-shaped steering

- **Goals (§45)** are open-ended movement: the executor walks
  the world model, the retry loop absorbs battles and dialogs,
  and refusals are route-capability statements ("no route
  without fly, surf"). A goal leaves the player wherever the
  destination is — usually where the storyline expects to be.
- **Quests** are leg-primitive transactions with semantic
  pre/postconditions (owned, balls, box headroom, full HP),
  each carrying its own travel logic (Fly-only travel; `go_pc`'s
  town table with a Fuchsia default; `_go_map`'s ride plus a
  dungeons-only gateway table). When their assumptions match
  the situation they are faster and safer than goals — heal
  serviced in ~3 s with a verified postcondition; the Mankey
  catch in 15 s with dex evidence. When they don't, they fail
  at the assumption, not the execution: a building-exit shape,
  a gateway table, an encounter-ground heuristic. And a quest's
  end position is wherever its internals leave the player
  (heal → a Fuchsia street) — the next phase's start assumptions
  are not part of the quest contract, which is exactly what
  §46.4's retries exposed.
- Rule of thumb: steer movement and open-ended errands with
  goals; steer well-formed transactions with quests, after
  verifying their preconditions from RAM — and check where the
  quest will leave the player before spending a boundary on it.

### 46.6 Residual gaps

- Diversion durability vs phase retries (§46.4) — the open
  structural item; mitigation sketched, not built.
- `_go_map`'s gateway table covers dungeons only; catch_wild
  travel is dependable only for habitats the generic ride can
  reach from the run's position (or behind a listed gateway).
- Warp-segmented habitats (Route 23's grass) need warp-aware
  within-map walking — leg machinery, out of quest scope.
- `go_pc`'s non-local default is Fuchsia regardless of
  proximity; from the Mansion that choice also stranded the
  next phase. A nearest-PC choice is an open design question.
- Each quest completion here rests on one live servicing;
  a diversion followed by a first-attempt phase completion
  from the diversion's own end position is demonstrated for
  travel (runA) and for goals (§45), not yet for heal/catch.

## 47. The diversion-durability fix: boundary re-basing (probe186)

Section 46.4's rewind, fixed as sketched there and proven
live in probe186 (throwaway lineages; canonical untouched).
The rule in one line: **a diversion that COMPLETES at a
phase boundary re-bases that phase's retry checkpoint onto
the post-diversion state; anything else changes nothing.**

### 47.1 The mechanism

Three small pieces, all in `play_full_game.py`:

1. **Completion recording** (`Ctx.diversions`). The two
   channel entry points are the only places a diversion can
   complete, and each now records it: `execute_goal`
   (a wrapper over the S45 retry loop) appends
   `{"kind": "goal", "summary": goal.key(), "detail": ...}`
   on success, and `execute_quest` appends the same shape
   when its outcome is `"executed"`. Refusals and failures
   record NOTHING — a refused diversion never moved the
   player, and a failed one's partial state is not a
   sanctioned timeline.
2. **The boundary window** (`Runner.run`). Before each
   boundary service the runner snapshots
   `len(ctx.diversions)`; after the service, growth in that
   window — and only that window — triggers
   `_rebase_after_diversion`. Diversions completed
   mid-phase (opening / Vermilion round services) are
   deliberately outside the window: they are already inside
   the running phase's own timeline, and the phase's
   success checkpoint carries them (S46.6's mid-phase
   exposure stays an open question; see 47.4).
3. **Adoption, gated** (`Runner._rebase_after_diversion`).
   The live state must read sane — not `in_battle`, not
   `in_dialog` — and the checkpoint save must succeed
   BEFORE `last_good` moves. The checkpoint is written to
   `run/checkpoints/` named after the checkpoint it
   supersedes (`13-dojo.state` -> `13-dojo-diverted.state`;
   a diversion before any checkpoint exists gets
   `00-<phase>-diverted.state`). Any gate failure logs
   `DIVERSION RE-BASE skipped ... retry base unchanged`
   and audits `adopted: false` with the reason — the
   failure mode degrades to exactly the pre-fix behaviour,
   never to a corrupt base. `discover_checkpoints` sorts a
   `-diverted` file after its plain sibling within the
   same phase index, so `--resume` (which takes the last
   entry) lands on the post-diversion truth, matching the
   in-process retry base.

**Audit shape** (one row per boundary that completed a
diversion, adopted or not):

```json
{"kind": "diversion-rebase", "source": "runner",
 "phase": "fuchsia", "checkpoint": ".../start-diverted.state",
 "superseded": ".../start.state",
 "diversions": [{"kind": "quest", "summary": "catch_wild",
                 "detail": "MANKEY caught on Route6 ..."}],
 "adopted": true, "detail": ""}
```

plus a `DIVERSION RE-BASE before phase ...` line in
progress.log naming the diversion(s), the new base and
the superseded checkpoint.

**Channel consistency needs no new machinery, by
construction.** The only cross-timeline channel state is
the consumption offset, and the directive source persists
it at poll time — during the service, before the re-base
is even considered. The audit file is append-only. So an
in-process retry (which never re-services anyway) and a
later `--resume` from the diverted checkpoint both
inherit exactly-once for free; S44's hook-stop wart does
not interact (a boundary stop halts via `stopped.state`,
the live post-diversion save, before any re-base question
arises). A unit test pins the resume case: a fresh
channel over the same files services nothing twice.

### 47.2 The proof (probe186)

| run | staging | result |
|---|---|---|
| A | S46 runC replayed verbatim: ckpt13 at fuchsia, catch_wild mankey @ Route 6 pre-Start | catch EXECUTED (10 s); RE-BASE note + audit row; fuchsia attempts 1–3 all failed on the Saffron gate, **every retry loaded `start-diverted.state`**; offline inspection of that file: **Route 6, dex 18, MANKEY owned** (pre-diversion file: SaffronCity, dex 17) |
| A2 | NEW process, `--state` = runA's `start-diverted.state`, goal SaffronCity pre-Start | goal EXECUTED (1 attempt, at SaffronCity (20,31)); a SECOND re-base fired (runA2's own `start-diverted.state`, superseding runA's — nesting works across processes); **fuchsia COMPLETED, wall 89.4 s**; `14-fuchsia.state`: FuchsiaPokecenter, **dex 18, MANKEY owned**, 6 badges |
| B | goal variant: ckpt13 at fuchsia, goal VermilionCity | goal EXECUTED (4 attempts, 9 s, Saffron's south gate crossed); RE-BASE; retries loaded the diverted checkpoint; offline: **VermilionCity (18,4)** — the retry base is the goal's end position, not Saffron |
| C | negative control — refusals: pidgey [owned] + CinnabarIsland goal + zapdos catch_static, one boundary | all three REJECTED with the S44/S46 details verbatim; **zero re-base rows, zero notes, no diverted file**; fuchsia completed undisturbed (141 s) |
| D | negative control — failed diversion: ckpt30 at victory-road, catch_wild ditto @ Route 23 | quest FAILED in 2 s ("0 encounters", the S46 shape); **zero re-base artifacts**; victory-road then COMPLETED from the pre-diversion state inside the observation window |
| E | fresh-boot regression | intro 5.5 s / starter 5.2 s / boulder 122.3 s / cascade 334.8 s (soak class: 3.6/3.5/88.7/258.8, slower only by shared CPU); PewterCity goal EXECUTED at a cascade round boundary (the S45 re-check), CinnabarIsland REJECTED; **no re-base** (mid-phase scope, as designed); clean stop halt |

**Before/after, stated plainly.** In S46 the identical
runC staging ended with the retry restoring the
pre-diversion checkpoint and the halted save at dex 17 —
the Mankey existed only in an audit row. In runA the
retry base IS the post-diversion state (dex 18 in the
checkpoint file itself), and in runA2 the phase then
completed in that timeline with the catch still owned.

**The one bend, stated plainly.** The brief's success
clause asked for the phase to complete ON RETRY in the
replayed scenario. It cannot, and the reason is the
phase's own contract, not the fix: `fuchsia_road` opens
with `_enter_saffron_pc`, which returns False unless the
player is in Saffron or its PC, and a Route 6 catch ends
on Route 6. No retry base — pre- or post-diversion —
changes that; in S46 the same attempts failed identically
(the rewind was only visible in WHAT the retry restored).
What the fix guarantees, and runA proves, is that the
retry resumes from post-diversion reality; completion in
the re-based timeline is proven by runA2's two-step arc
(diversion -> re-base -> travel goal -> re-base -> phase
completes, catch intact). A single-process variant would
need a phase whose entry gate the diversion's end
position satisfies — heal-at-the-phase's-own-PC is the
natural candidate when one is wanted.

### 47.3 Tests

Ten new unit tests (suite 337 -> **347, all green**):
`DiversionRebaseTests` (completed -> re-base with the
diverted file as the retry load; no-diversion run
byte-identical to pre-fix behaviour; mid-battle state
blocks adoption; failed save blocks adoption; a
first-boundary diversion replaces the fresh-reboot retry;
discovery prefers `-diverted` within an index),
`DiversionRecordTests` (goal success records, goal
failure doesn't, quest records only on `executed`), and
`RebaseChannelIntegrationTests` (real channel + runner:
the re-based retry never re-services, and neither does a
fresh channel over the same files — the resume case).

### 47.4 What did not change, and residual notes

- Diversion-free runs are untouched: same checkpoints,
  same loads, same notes (pinned by test and by runE).
- Mid-phase services still do not re-base (S46.6's open
  question, deliberately preserved): a mid-phase
  completion rides on the phase's own success checkpoint,
  and a phase that fails after one retries from its
  pre-phase base. If that ever bites live, the same
  window trick applies at round boundaries.
- The sane gate is conservative: a spurious `in_dialog`
  read at a boundary would skip a re-base (loudly, in log
  and audit) rather than adopt a bad base. It did not
  misfire in any probe186 run.
- The S45 `/state.json` polling hazard is untouched and
  still in force: every probe186 run was driven by
  file-watching only.

## 48. The steering skill file (probe187/188, 2026-12-01): the channel, packaged for any agent

Vlad's observation after SS44-47: the steering now happens
via an API such that any agent given a skill file could hit
the API and influence the game. This section's deliverable
is that file: `docs/steering-skill.md`, a self-contained
document - launch, observation, exact directive/control
shapes, the 15-quest catalogue, verdict/audit formats,
service-point semantics, SS44-47's lessons, and the fences
(localhost-only, no auth; propose-and-verify; no raw-input
backdoor) - with every claim verified against the code, not
the docs prose. README's redirect section points at it; a
pointer also lives in Max's custom-skills
(`pokemon_steering/SKILL.md`) naming the repo file canonical,
so a fresh clone carries the capability with it.

### 48.1 The exercise, round 1 (probe187): the document was fine; the boot wasn't

A fresh-eyes agent, given ONLY the skill file, failed to
steer anything: every fresh boot died in phase 1 within
~10 s - `player naming did not confirm (expected Oak's
'So your name is...' line)` - on three launches. Its
friction log (9 items) is the round's real yield; the
failure itself root-caused separately:

- **The stale battery save.** A/B-proven both directions
  on the pristine 684e87b tree: with
  `~/workspace/pokemon-play/pokered.gbc.ram` (a leftover
  32 KB SRAM image, mtime 2026-11-23) beside the ROM, a
  fresh boot fails intro deterministically, 0 checkpoints;
  with a ROM copy that has no `.ram` sibling, intro /
  starter / boulder complete (Boulder badge, cascade
  rounds under way at the 150 s cut). PyBoy loads
  `<rom>.ram` as cartridge SRAM, and a leftover save
  changes the boot flow under the intro driver's feet.
  (Why the SS44/45 fresh boots passed is consistent:
  their staging ROM copies carried no stale sibling.)
  Not a code bug and not the S47 work-in-progress (the
  shared tree's uncommitted edits were the first suspect,
  exonerated by the pristine-clone repro) - an environment
  prerequisite the document now states in S1: fresh boots
  need a ROM copy with no `.ram` beside it; `--state` /
  `--resume` lineages are unaffected.
- **Document fixes from the friction log:** environment
  prerequisites (PyBoy 2.9.0; retail Red md5
  `3d45c1ee9abd5738df46d2bdda8b57dc`; the `.ram` rule);
  healthy-boot markers (01-intro.state within seconds) vs
  the ~10 s death signature; run-dir files are created
  lazily (an absent audit before the first directive is
  normal); `--resume` is meaningless before the first
  checkpoint; `RUN STOPPED` (phase failure) vs
  `RUN HALTED by directive stop` (yours, with
  stopped.state) contrasted; `kill %1` replaced by
  PID-by-command-line (bracket-pattern pgrep), with a
  shared-machine co-tenancy fence (probe186's concurrent
  runE was observed and left alone); POSTing to a
  finished-but-serving run queues into a dead channel -
  check the run is alive first, and a pending line would
  be consumed by a future `--resume` of that directory.

### 48.2 The exercise, round 2 (probe188): document-alone, end to end

Re-run from the pristine tree under the fixed document
(clean ROM copy in the scratch dir, file-watching only):
intro OK in 5.9 s; the PewterCity goal injected mid-boulder
executed (3 attempts - two battle-interrupted - arriving
PewterCity (18,31), the S45 tile); a heal sent ~20 s AFTER
the goal completed was serviced once the storyline had
carried the player back into Viridian Forest and refused
verbatim (`cannot reach a Pokecenter from ViridianForest
(no local center, no Fly carrier)`) - a correct refusal
that exposed a staging flaw in the worked example, fixed
as the **batching rule** (skill S3.5/S6): directives that
arrive during a service pass are handled by that same
pass in file order, so a directive that depends on a
diversion's end position must ride in the same batch.
Re-sent batched (goal + heal back-to-back): goal executed
(7 attempts), heal executed 2 s later in the same service
(`party healed at PewterPokecenter`). Clean stop via
`{"action": "stop"}`: `RUN HALTED`, stopped.state saved
with resume instructions; the leftover viewer was killed
by PID; the concurrent probe186 process was verified
untouched. The S47 durability section of the skill was
written after 6027c69 landed, from S47's code and audit
shapes, including its two stated limits (mid-phase
services do not re-base; durability does not promise the
next phase's entry gate will accept the diversion's end
position).

**Suite: 347/347** (unchanged - this section adds no code).
Canonical probe178 hash re-verified after all exercise
runs.

## 49. The recorded full run (probe189, 2026-12-01): the campaign, filmed

Vlad's call (2026-12-01, reversing his earlier decline):
record the full run and export it to video for YouTube -
"it's fine if it's the super FPS frame rate". A first
coordinator died ~5 minutes into the job leaving unverified
work in the tree (a PhaseRecorder in play_full_game.py, an
assemble_recording.py, tests); a recovery dispatch audited
it before anything ran on it.

### 49.1 The recorder, audited and kept as designed

`--record DIR` on play_full_game.py: the emulator frame
hook (every 16 frames, shared with the S44 directive hook)
keeps 1-in-N frames (default N=64) of each phase ATTEMPT,
piped raw to a per-attempt ffmpeg; the Runner opens a
segment at attempt start and closes it with the verdict -
a winning attempt's segment is renamed into place, a
failed attempt's is deleted but logged in
`DIR/frames.jsonl` (won=false, segment=null), so the film
is by construction the winning segment of every phase in
storyline order and the failures survive as an honest
ledger. `assemble_recording.py` refuses to assemble
unless every phase has exactly one filmed win, stream-
copies the 34 segments, verifies duration against the
frame log (re-encode fallback), and writes YouTube
chapters from kept-frame counts. Audit: read in full;
10/10 recorder tests; suite 357/357 (347 + 10); live
smoke (boot -> boulder, scratch dirs) produced segments
at exactly 800x720 / 60 fps with frame counts matching
the log to the frame, advancing pictures, real content.

One measured characteristic, disclosed rather than fixed:
capture rides the frame hook, and `PyBoyEmulator._step`
ticks the core directly, so during step-driven walking
the hook fires only when tick-driven code runs. Kept
density vs the 1-in-64 ideal: intro 0.97, starter 0.81,
boulder 0.50, run-wide 0.698. Chapters are computed from
kept frames, so timestamps are exact regardless; the
only cost is that walking stretches are sampled more
thinly than battles. Rewriting the proven step driver on
the eve of a 3.5-hour run to fix a cosmetic density
variation was judged the worse trade.

### 49.2 The campaign

Fresh boot, supervisor off, the S42/S43 programme as
baked in (TM11 BubbleBeam, 52/38 Silph gates, S28 learn
plans), clean staged ROM (md5 3d45c1ee..., no .ram
sibling per S48). Four processes: the launch and three
--resume relaunches. Two were platform process kills
(the S43 pattern): mid-Celadon at ~03:29 UTC and
mid-Fuchsia at ~05:25; each cost only the in-flight
attempt (~330 s / ~110 s, never logged as attempts -
the recorder's segment died with its process; the
orphaned .part.mp4 was removed and the resume re-used
the sequence number, by design). One was the runner's
own stop at the Rocket Hideout (below). The fourth
ran phases 14-34 with a single mid-stop at the Elite
Four (below).

**The Hideout stop, diagnosed.** Hideout failed 3
attempts in one process, each faster than the last
(227.2 / 57.6 / 20.6 s, verify: Silph Scope x0). The
phase driver logs nothing internally, so the failure
was reproduced offline from 07-celadon.state in a
fresh process with run_real's helpers traced: it won
end-to-end (rocket_hideout 136.6 s, beat_giovanni_hq
160.4 s, Scope x1, healed). Root cause is process
state, not the phase or the checkpoint: an in-process
phase retry reloads the checkpoint into the SAME
executor, whose EpisodicMemory keeps attempt 1's
learned blocked edges (load_state rebuilds the
executor only when the emulator is fresh; S45's
memory.forgive lives in the directive-goal path, not
phase retries). Attempt 1's deep failure - the trace
shows the B4F arrow-pocket 'stuck' wanderings it
recovered from in the diag - poisoned the graph its
retries then navigated by. Fresh-process resume won
hideout first try (308.4 s). The same signature
(shrinking attempts) is worth recognising anywhere
in-process retries degrade.

Also on the ledger: tower (1 failure, 395.4 s),
mansion-blaine (1 failure, 3.9 s - an instant early
gate), league-assemble (1 failure, 64.0 s) - all won
on the in-process retry.

**The Elite Four: five attempts.** Blackouts at
725.8 / 475.9 / 328.4 s (process 3), a resume, then
559.1 s and the win at 648.1 s - one attempt more
than S43's four, the same shape: deep runs (the
winner's party screen mid-Champion-fight shows
Lapras 53 and Blastoise 67 fainted, Snorlax 49
standing at 65/238) before the one that holds.
Final state (RAM-verified by the phase verify):
Pallet Town (5,6), 8 badges, money 108,701 (S43's
run: 107,943); final party Blastoise 67 / Lapras 53 /
Snorlax 49 / Arcanine 52 / Oddish 18 / Voltorb 16.

### 49.3 The numbers

Winning-attempt walls sum to **9,531.3 s ~ 2 h 39 min**
of emulator wall - faster than S43's 12,647 s, the
difference concentrated in silph (3,278.3 s for grind
+ building in ONE attempt, vs S43's ~5,304 s across a
rehearsal salvage) and dratini (83.5 s vs 715.9 s of
fishing luck), against slower sabrina (429.1 vs 93.8)
and tower (223.9 + a 395.4 s failure). Failed attempts
add 2,857.9 s logged (plus the ~440 s of killed
partials): true machine cost ~3 h 28 min across four
processes, 03:05-06:57 UTC. Per-phase winning walls
and kept frames are in probe189/recording/frames.jsonl;
the chapter table in the description file is computed
from them.

**The film:** 224,265 kept frames from 20,557,550
emulated frames (~95.6 h of Game Boy time at 59.73 fps)
-> **1:02:17 at 60 fps**, 800x720 (160x144 x5,
nearest-neighbour), H.264, silent, 991,743,639 bytes.
Effective time-lapse ~92x. Assembled by stream copy;
the assembler's duration check passed, and frames were
spot-verified at six timestamps (boot, hideout,
sabrina, the Champion-fight party screen, and the
final Pallet Town frame in front of Red's house).

Deliverables in ~/workspace/pokemon-play/probe189/:
pokemon-red-full-run.mp4, pokemon-red-full-run
.chapters.txt, pokemon-red-full-run.description.txt
(title suggestion, honest blurb, chapters, production
notes naming the 10 excluded failed attempts and the
two process kills). Canonical probe178 untouched
(sha256 b21f983c... re-verified after the run).

**Suite: 357/357.** The recorder, assembler and their
tests are committed with this section.
