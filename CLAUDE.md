# CLAUDE.md

Guidance for working in this repository.

## What this project is

**Pallet-CC** is an air-cargo **pallet packing** system trained with deep
reinforcement learning. An agent places a stream of boxes onto a pallet one at
a time, choosing *which* item (from a lookahead window), *where* (an Empty
Maximal Space candidate), and in *which* of two 90° orientations, to maximise
volume utilisation while respecting physical stability, weight, and
centre-of-gravity constraints.

It is an adaptation of **GOPT** (*Generalizable Online 3D Bin Packing via
Transformer-based DRL*, RA-L 2024 — original README preserved at
`docs/README.md`). The fork replaces the generic bin with a pallet model that
adds: per-item **weight**, a **weightmap**, **payload / gross-weight limits**,
**centre-of-gravity** tracking, **net-margin** rim exclusion, **heavy-bottom**
ordering, post-episode **net stability** checks, and a **k-item lookahead
window**.

Not a git repository. `MTP` in the path = Master's Thesis Project.

## Repo layout

Core RL code (`arguments.py`, `tools.py`, `model.py`, `render.py`,
`mycollector.py`, `masked_ppo.py`, `masked_a2c.py`, `ts_train.py`,
`ts_test.py`) plus `envs/Packing/`, `tianshou/`, and `cfg/` stay flat at the
repo root — these are the primary entry points and are imported by bare name
(`import arguments`, `from tools import ...`) from scripts that expect to run
with the repo root on `sys.path` and as their working directory.

- `eval/` — every non-training script: `test_single.py` (was `test.py`),
  `test_batch.py` (was `test_multi.py`), `baseline.py`, `baseline_batch.py`
  (was `batch_baseline.py`), `compare_heuristics.py`, `llm_baseline.py`. Each
  inserts the repo root onto `sys.path` itself
  (`sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))`)
  so they can be run as `./gopt_env/bin/python eval/<script>.py` from the repo
  root — but they still must be run from the repo root (their `CONFIG_FILE` /
  `data/...` / `results/...` path constants are relative to it). That
  `sys.path` line must come *before* any `tianshou`/`tools`/`arguments`/
  `ts_train` import in the file, or the vendored `tianshou/` gets shadowed by
  whatever `tianshou` pip package is on the venv (breaks with
  `ModuleNotFoundError: No module named 'gym'`).
- `data/` — evaluation inputs: `input.txt`, `v3_test_cases.txt`,
  `v5_test_cases.txt`.
- `results/` — recorded run outputs kept as thesis evidence:
  `baseline_results_v4.txt`/`_v5.txt`, `batch_results_v4.txt`/`_v5.txt`,
  `heuristic_comparison.txt`, `llm_results_v5.txt`. Note the version-naming
  drift: these are named v4/v5 even though the configs they came from are
  called "V3" and "V5" — not yet reconciled.
- `docs/` — `README.md` (original GOPT README), `issues.txt` (known bugs),
  `declutter_plan.txt`, `tooling_suggestions.txt`.
- `report/` — thesis figures/logs, kept as-is.
- `logs/`, `output/` — gitignored, regenerated locally by training/eval runs.

## Running things

The Python venv is **`gopt_env/`** (Python 3.13). Use `./gopt_env/bin/python`.
**Tianshou 0.5.0 is vendored** in `tianshou/` (not pip-installed) and imports
from the local copy — do not assume the pip version. All commands below are
run from the repo root.

```bash
# Train (PPO by default). NOTE: arguments.py default --config is a nonexistent
# path, so --config is effectively required.
./gopt_env/bin/python ts_train.py --config cfg/config.yaml

# Evaluate a checkpoint over 1000 episodes
./gopt_env/bin/python ts_test.py --config cfg/config.yaml --ckp logs/<run>/policy_step_final.pth

# Single episode → PNGs + GIF in output/ (edit CONFIG_FILE/CHECKPOINT/INPUT_FILE
# constants at the top of the file; reads items from data/input.txt)
./gopt_env/bin/python eval/test_single.py

# Batch the trained policy over multi-case files in data/ (edit the CONFIGURE block)
./gopt_env/bin/python eval/test_batch.py

# Non-RL baselines & heuristics for comparison (edit CONFIGURE block in each)
./gopt_env/bin/python eval/baseline.py            # Greedy + py3dbp online/offline, single case
./gopt_env/bin/python eval/baseline_batch.py       # baselines over a multi-case file
./gopt_env/bin/python eval/compare_heuristics.py   # greedy rules over the EMS action space
./gopt_env/bin/python eval/llm_baseline.py         # Claude as a packing agent (needs ANTHROPIC_API_KEY in .env)
```

Flags handled by `arguments.py`: `--config`, `--ckp`, `--no-cuda`, `--device N`,
`--test-episode`, `--render`. On Mac there is no CUDA, so it falls back to CPU.

## Configs (`cfg/`)

- **`config.yaml`** — "V3": `box_type: fixed`, a hardcoded `fixed_items` list,
  weight constraints effectively off. The debugging/known-solution setup.
- **`config_v5.yaml`** — "V5": `box_type: random`, items drawn by
  `WeightedBoxCreator` from a size range derived from `*_frac` fractions of the
  pallet dims; geometry-only reward; higher lr/entropy, more epochs.

`arguments.get_args()` expands the item set: `box_size_set` is built as the
cartesian product of footprint/height ranges (`foot_min/max_frac × pallet`,
`h_min/max_frac × max_H`, `step`), unless `fixed_items` is given, in which case
it is used verbatim. Reward weights live under the `reward:` block
(`lambda_flat`, `lambda_weight_order`, `lambda_cog`).

## Architecture / data flow

```
arguments.py   → loads YAML, builds box_size_set, merges CLI args (OmegaConf)
ts_train.py    → make_envs (SubprocVectorEnv) + build_net + Masked{PPO,A2C} + onpolicy_trainer
   tools.py    → registration_envs() registers gym id 'PalletPack-v1'; set_seed; CategoricalMasked
envs/Packing/  → the environment package
model.py       → ShareNet backbone + ActorHead + CriticHead (Packing Transformer)
mycollector.py → PackCollector: tianshou Collector + pallet metrics from info dict
masked_ppo.py / masked_a2c.py → policies that inject the action mask into the dist
render.py      → VTKRender (live/offscreen 3D visualisation)
```

### Environment (`envs/Packing/`)

- **`palletEnv.py`** (`PalletEnv`, gym id `PalletPack-v1`) — the gym.Env.
  - **Action** is a flat integer decoded as
    `item_idx = a // (k_placement*2)`, `orient = (a % (k_placement*2)) // k_placement`,
    `ems_idx = (a % (k_placement*2)) % k_placement`.
    Action space size = `k_max * k_placement * 2`.
  - **Observation** is `{'obs': flat float32, 'mask': MultiBinary}` where `obs`
    concatenates: heightmap (L×W), normalised weightmap (L×W), item window
    (`k_max×2×4` — both orientations per slot), EMS candidates
    (`k_max×k_placement×6`). The layout is split back apart by
    `model.obs2input`.
  - **k-lookahead**: each episode samples `k_lookahead ∈ [1, k_max]` uniformly so
    the policy handles all window sizes. `_fill_window` / `_drop_item` manage the
    sliding window.
  - **Reward** (`_compute_reward`): volume fraction of placed item + `lam_flat`·
    flatness − `lam_wo`·weight-order penalty − `lam_cog`·CoG offset.
  - **Done** when the mask is all-zero (no feasible placement) or the lightest
    remaining item would exceed payload.
  - Rotation IS applied at placement: `_idx_to_pos` returns the unrotated
    `[l, w, h]` plus the `orient` flag, and `PalletContainer.place_box` swaps to
    `(w, l)` when `rot_flag` is set (so the commented-out rotated-`dim` line must
    stay commented — uncommenting it would rotate twice). The only thing that
    uses the *unrotated* dims wrongly is `render_box` (visual only). See
    `docs/issues.txt` for known bugs.
- **`palletContainer.py`** (`PalletContainer`) — all the physics: heightmap,
  weightmap, EMS candidate generation with net-margin clipping (`candidate_from_EMS`),
  feasibility checks (`_check_ems`: size→boundary→margin→gravity→height→payload→
  stability→heavy-bottom), stability (`is_stable`: ≥50% base support or CoG inside
  convex hull of support points), and metrics (`get_volume_ratio`,
  `get_weight_ratio`, `get_cog_offset`, `get_height_std`, `check_net_stability`).
- **`ems.py`** — `compute_ems(heightmap, container_h)` returns Empty Maximal
  Spaces as `[x1,y1,z1,x2,y2,z2]` via corner/border/stair-corner scanning. This is
  the core placement-candidate generator (the GOPT "Placement Generator").
- **`box.py`** — `Box` value object (dims, position, weight).
- **`palletCreator.py`** — `WeightedBoxCreator` (random items with a
  density-based weight model) and `FixedBoxCreator` (deterministic replay,
  optional shuffle). Both expose a `preview`/`drop_box` buffer interface.

### Network (`model.py`) — "Packing Transformer"

`ShareNet` is a shared backbone for actor and critic. It encodes the item window
(`item_encoder`), EMS candidates (`placement_encoder`), and weightmap (a small
CNN with `AdaptiveAvgPool2d(1)`, making it size-agnostic), then runs
`num_layers` `EncoderBlock`s of cross-attention between item and EMS embeddings.
`ActorHead` produces per-(item×orient, EMS) logits via a **block-diagonal bmm**
(item *i* is only scored against its own `k_placement` candidates).
`CriticHead` sum-pools the embeddings into a scalar value.

### Masking

`tools.CategoricalMasked` sets invalid-action logits to `-1e18`. The mask travels
inside the observation (`obs.mask`); `MaskedPPOPolicy.forward` /
`MaskedA2CPolicy.forward` read it and pass it to the distribution. With
`_deterministic_eval`, evaluation takes the argmax.

## Outputs & artifacts

- `logs/<run_name>/` — per-run TensorBoard logs + a snapshot of `config`,
  `model.py`, `arguments.py`, plus `policy_step_best.pth`, `checkpoint.pth`,
  `policy_step_final.pth`. Run name encodes pallet size, scheme, `k_placement`,
  `k_max`, `box_type`, algo, seed, optimizer, timestamp. Gitignored.
- `output/` — `step_*.png`, `packing_sequence.gif`, `episode_log.txt` from
  `eval/test_single.py`. Gitignored, recreated on every run.
- `report/` — thesis report figures/logs, kept as-is.
- `data/`, `results/` — evaluation inputs and recorded results for the
  RL-vs-baseline comparison (see Repo layout above).

## Code style

House style for the refactor pass and all new code. Keep changes to
*readability*, not behavior — physics/RL logic must stay bit-for-bit
equivalent unless a change is explicitly called out and verified.

- **Naming**: `snake_case` for functions/variables/modules, `PascalCase` for
  classes, `UPPER_SNAKE_CASE` for module-level constants (e.g. `CONFIG_FILE`).
  Names should say what a value *is*, not its type (`pallet_size` not
  `pallet_size_list`). Keep the existing domain vocabulary (`ems`, `cog`,
  `heightmap`, `k_lookahead`, etc.) — don't rename physics/RL terms to
  "clearer" generic ones.
- **Type hints**: add them to function signatures you touch (params + return)
  when the type isn't obvious from the name or a default value. Don't do a
  blanket pass adding hints to untouched code, and don't hint obvious locals.
- **Docstrings**: one-line `"""Summary."""` for any public function/class
  whose behavior isn't obvious from its name and signature. Skip trivial
  getters/dataclass-style `__init__`s. No multi-paragraph docstrings, no
  param-by-param docstring blocks — the signature (with type hints) carries
  that.
- **Comments**: explain *why*, never *what*. A comment is justified only for
  a non-obvious invariant, a workaround, or a subtlety a reader would
  otherwise miss (e.g. the rotation-order note on `palletEnv.py`'s
  `_idx_to_pos`, or the sentinel-value note in `ems.py`). Delete comments
  that just restate the code.
- **Imports**: stdlib, then third-party, then local — one blank line between
  groups, alphabetized within a group. No wildcard imports. No unused
  imports.
- **Line length**: soft limit ~100 cols; break for readability, not to hit an
  exact number.
- **Errors**: validate only at real boundaries (CLI args, config/file
  loading, external API calls). Don't add defensive checks for states the
  code already guarantees internally — that's noise, not safety, in a
  research codebase like this one.
- **Functions**: prefer small, single-purpose functions over long ones, but
  don't split a cohesive physics/math routine just to shorten it — clarity
  of the algorithm beats line count (e.g. `_check_ems`'s ordered checks
  should stay one function).
- **No behavior changes disguised as cleanup**: if a refactor pass reveals an
  actual bug, stop and flag it separately (see `docs/issues.txt` /
  `docs/resolved_issues.txt` for the format) rather than silently fixing it
  inline.
- **Formatting**: standard `black`-compatible 4-space indentation; no
  reformatting-only diffs mixed with logic edits — keep them as separate
  passes if both are needed.

## Refactor sequence

Files ordered smallest/most-isolated → largest/most-central, so the style
settles on low-risk files before touching the physics/RL core. Do one file
per pass, verify (`py_compile` + a smoke run per "Running things" above)
before moving to the next:

1. `envs/Packing/box.py`
2. `arguments.py`
3. `tools.py`
4. `render.py`
5. `envs/Packing/palletCreator.py`
6. `envs/Packing/ems.py`
7. `masked_a2c.py`
8. `masked_ppo.py`
9. `mycollector.py`
10. `envs/Packing/palletContainer.py`
11. `envs/Packing/palletEnv.py`
12. `model.py`
13. `ts_train.py`
14. `ts_test.py`
15. `eval/baseline.py`
16. `eval/test_single.py`
17. `eval/test_batch.py`
18. `eval/baseline_batch.py`
19. `eval/compare_heuristics.py`
20. `eval/llm_baseline.py`

## Conventions

- Dimensions/positions are integer grid units; `(l, w, h, weight)` tuples
  throughout, with `weight` in kg.
- Many of the runnable scripts (`eval/test_single.py`, `eval/test_batch.py`,
  `eval/baseline.py`, `eval/baseline_batch.py`, `eval/compare_heuristics.py`,
  `eval/llm_baseline.py`) are configured by editing `CONFIG_FILE` /
  `CHECKPOINT` / `*_FILE` constants near the top rather than via CLI flags.
  Check that block before running.
- Keep the env's physics in sync across `palletContainer.py` and the baselines —
  `eval/baseline.py` deliberately reimplements the same gravity/stability/margin
  rules so comparisons are fair.

## Git commit policy
- Never add a `Co-Authored-By: Claude` (or any Anthropic-related) trailer to commit
  messages. Commit messages should list only human authors.