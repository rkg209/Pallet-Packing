#!/usr/bin/env bash
# verify_pipeline.sh
# ==================
# End-to-end smoke test for Pallet-CC: train -> evaluate the RL policy ->
# run every non-RL baseline -> compare them all on the SAME input file.
#
# Run from the repo root:  ./verify_pipeline.sh
#
# Notes:
#   - Uses cfg/config_v5.yaml (box_type: random) + data/v5_test_cases.txt
#     for every stage so the RL-vs-baseline comparison is apples-to-apples.
#     eval/*.py ship with mixed CONFIGURE-block defaults (some point at
#     config.yaml + v3 cases); this script overrides those constants at
#     runtime (via importlib, patching the loaded module's attributes
#     before calling its main()) instead of hand-editing the files, so
#     the repo is left untouched and every stage reads the same
#     config/test cases. (Plain `runpy.run_path` does NOT work for this:
#     it returns a *copy* of the execution namespace, so mutating it
#     after the fact does not affect the globals already closed over by
#     the module's functions.)
#   - Training runs the full schedule from cfg/config_v5.yaml (not a
#     truncated smoke run) so the resulting checkpoint is representative.
#   - The LLM baseline is optional and skipped unless ANTHROPIC_API_KEY is
#     set (in .env or the environment) — it costs API credits.
#   - CAUTION: results/batch_results_v5.txt, results/baseline_results_v5.txt,
#     results/heuristic_comparison.txt and results/llm_results_v5.txt are
#     tracked thesis-evidence files (see CLAUDE.md). Running this script
#     overwrites them with fresh output — commit or stash first if you
#     want to keep the existing ones for comparison.
#   - Stop after any step that fails before moving to the next one.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY=./gopt_env/bin/python
CONFIG=cfg/config_v5.yaml
TEST_CASES=data/v5_test_cases.txt

echo "################################################################"
echo "# 0. Sanity: interpreter, vendored tianshou, env registration"
echo "################################################################"
$PY -c "
import torch, tianshou
print('torch     ', torch.__version__)
print('tianshou  ', tianshou.__version__, tianshou.__file__)
from tools import registration_envs
registration_envs()
import gymnasium as gym
print('PalletPack-v1 registered:', 'PalletPack-v1' in gym.envs.registry)
"

echo
echo "################################################################"
echo "# 1. Train (PPO, cfg/config_v5.yaml)"
echo "################################################################"
$PY ts_train.py --config "$CONFIG" --no-cuda

# Pick up the checkpoint that training just produced.
LATEST_RUN=$(ls -td logs/*/ | head -1)
CHECKPOINT="${LATEST_RUN}policy_step_final.pth"
echo "Using checkpoint: $CHECKPOINT"
test -f "$CHECKPOINT"

echo
echo "################################################################"
echo "# 2. Evaluate the checkpoint over test-episode rollouts"
echo "################################################################"
$PY ts_test.py --config "$CONFIG" --ckp "$CHECKPOINT" --no-cuda --test-episode 20

# Loads an eval/*.py file as a real module (so its functions' __globals__
# are the same dict we patch, unlike runpy.run_path), overrides the given
# CONFIGURE-block constants, then calls main(). Usage:
#   run_override <path> KEY=VALUE [KEY=VALUE ...]
run_override() {
    local script="$1"; shift
    local py_overrides=""
    for kv in "$@"; do
        key="${kv%%=*}"
        val="${kv#*=}"
        if [ "$val" = "__NONE__" ]; then
            py_overrides+="mod.${key} = None
"
        else
            py_overrides+="mod.${key} = '${val}'
"
        fi
    done
    $PY - <<PYEOF
import importlib.util
spec = importlib.util.spec_from_file_location('_verify_mod', '$script')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
$py_overrides
mod.main()
PYEOF
}

echo
echo "################################################################"
echo "# 3. Single-episode inspection -> output/*.png + packing_sequence.gif"
echo "################################################################"
run_override eval/test_single.py \
    CONFIG_FILE="$CONFIG" \
    CHECKPOINT="$CHECKPOINT" \
    INPUT_FILE=__NONE__   # random items drawn from $CONFIG instead of data/input.txt

echo
echo "################################################################"
echo "# 4. RL policy over the full multi-case file -> results/batch_results_v5.txt"
echo "################################################################"
run_override eval/test_batch.py \
    CONFIG_FILE="$CONFIG" \
    CHECKPOINT="$CHECKPOINT" \
    TEST_CASES_FILE="$TEST_CASES" \
    RESULTS_FILE=results/batch_results_v5.txt

echo
echo "################################################################"
echo "# 5. Baseline 1 — Greedy + py3dbp online/offline, single case"
echo "################################################################"
$PY eval/baseline.py --config "$CONFIG" --input data/input.txt

echo
echo "################################################################"
echo "# 6. Baselines over the SAME multi-case file -> results/baseline_results_v5.txt"
echo "################################################################"
run_override eval/baseline_batch.py \
    CONFIG_FILE="$CONFIG" \
    TEST_CASES_FILE="$TEST_CASES" \
    RESULTS_FILE=results/baseline_results_v5.txt

echo
echo "################################################################"
echo "# 7. Greedy heuristics over the EMS action space -> results/heuristic_comparison.txt"
echo "################################################################"
run_override eval/compare_heuristics.py \
    CONFIG_FILE="$CONFIG" \
    TEST_CASES_FILE="$TEST_CASES" \
    RESULTS_FILE=results/heuristic_comparison.txt

echo
echo "################################################################"
echo "# 8. LLM baseline (optional — needs ANTHROPIC_API_KEY) -> results/llm_results_v5.txt"
echo "################################################################"
if $PY -c "
import os
from dotenv import load_dotenv
load_dotenv()
raise SystemExit(0 if os.getenv('ANTHROPIC_API_KEY') else 1)
" 2>/dev/null; then
    run_override eval/llm_baseline.py \
        CONFIG_FILE="$CONFIG" \
        TEST_CASES_FILE="$TEST_CASES" \
        RESULTS_FILE=results/llm_results_v5.txt
else
    echo "ANTHROPIC_API_KEY not set — skipping LLM baseline."
fi

echo
echo "################################################################"
echo "# DONE — compare these against each other (same config + test cases):"
echo "#   RL policy   : results/batch_results_v5.txt"
echo "#   Baselines   : results/baseline_results_v5.txt"
echo "#   Heuristics  : results/heuristic_comparison.txt"
echo "#   LLM         : results/llm_results_v5.txt (if run)"
echo "################################################################"
