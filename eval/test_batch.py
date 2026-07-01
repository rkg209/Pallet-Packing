"""
test_batch.py
=============
Runs a trained RL policy on every test case in a multi-case .txt file
(data/v3_test_cases.txt or data/v5_test_cases.txt) and writes a compact
results file with volume ratio and items packed for each case.

CONFIGURE THE THREE VARIABLES BELOW, then run:
    python3 eval/test_batch.py

The multi-case file format is the same as data/v3_test_cases.txt /
data/v5_test_cases.txt:
  - Lines starting with  # TC-XX  or  # VX-XX  begin a new test case.
  - Lines with 4 numbers are item data (l w h weight).
  - All other lines are ignored.

Output: a plain-text results file you can hand directly to Claude for
report analysis.
"""

import os
import sys
import importlib
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from tianshou.data import Batch
from tianshou.utils.net.common import ActorCritic
from tools import registration_envs, set_seed, CategoricalMasked
from masked_ppo import MaskedPPOPolicy
import arguments as arguments_module
from ts_train import build_net

import gymnasium as gym

# ═══════════════════════════════════════════════════════════════════
# CONFIGURE HERE
# ═══════════════════════════════════════════════════════════════════

CONFIG_FILE   = 'cfg/config_v5.yaml'
CHECKPOINT    = 'logs/PalletPack-v1_10-10-10_EMS_80_k1_random_PPO_seed42_Adam_2026.05.22-19-43-03/policy_step_final.pth'   # ← change this
TEST_CASES_FILE = 'data/v5_test_cases.txt'           # ← or data/v3_test_cases.txt
RESULTS_FILE  = 'results/batch_results_v5.txt'          # output file

# ═══════════════════════════════════════════════════════════════════


def parse_test_cases(path):
    """
    Parse a multi-case test file into a list of (case_id, items) tuples.

    A new test case begins on any comment line whose first token after '#'
    starts with TC- or V (e.g. # TC-01, # VA-01, # VB-07).  The label on
    that line (everything up to the first '|' or end-of-line) becomes the
    case ID.  Item lines are 4-number lines following the case header.
    """
    cases = []
    current_id    = None
    current_items = []
    current_desc  = ''

    with open(path) as f:
        for raw in f:
            line = raw.strip()

            # ── blank line ──────────────────────────────────────
            if not line:
                continue

            # ── comment line ────────────────────────────────────
            if line.startswith('#'):
                text = line[1:].strip()

                # Check if this looks like a case header
                # Patterns: "TC-01: ...", "VA-01: ...", "VB-07: ..."
                first_token = text.split(':')[0].strip() if ':' in text else ''
                is_case_header = (
                    first_token.startswith('TC-') or
                    (len(first_token) >= 4 and first_token[0] == 'V'
                     and first_token[1].isalpha() and first_token[2] == '-')
                )

                if is_case_header:
                    # save previous case
                    if current_id and current_items:
                        cases.append((current_id, current_desc, current_items))
                    current_id    = first_token
                    current_desc  = text.split(':')[1].strip() if ':' in text else text
                    # strip everything after first '|' for brevity
                    current_desc  = current_desc.split('|')[0].strip()
                    current_items = []
                continue

            # ── data line ────────────────────────────────────────
            parts = line.split()
            if len(parts) == 4:
                try:
                    item = (int(parts[0]), int(parts[1]),
                            int(parts[2]), float(parts[3]))
                    current_items.append(item)
                except ValueError:
                    pass   # not a data line

    # flush last case
    if current_id and current_items:
        cases.append((current_id, current_desc, current_items))

    return cases


def run_episode(env, policy, device):
    """
    Run one episode with the given policy.
    Returns (volume_ratio, items_packed, total_reward).
    """
    obs, _ = env.reset()
    done   = False
    total_reward = 0.0

    while not done:
        mask = obs['mask']
        if not np.any(mask):
            break

        obs_t  = torch.as_tensor(obs['obs'],  dtype=torch.float32).unsqueeze(0)
        mask_t = torch.as_tensor(mask,        dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            result = policy(Batch(obs=Batch(obs=obs_t, mask=mask_t)))

        action = result.act.item()
        obs, reward, terminated, truncated, info = env.step(action)
        done          = terminated or truncated
        total_reward += reward

    return (float(info['ratio']),
            int(info['counter']),
            float(total_reward))


def make_env(args, fixed_items):
    registration_envs()
    pallet_size = list(args.env.pallet_size)
    env = gym.make(
        args.env.id,
        pallet_size   = pallet_size,
        max_H         = int(args.env.max_H),
        pallet_tare   = float(args.env.pallet_tare),
        max_gross_weight = float(args.env.max_gross_weight),
        net_margin    = int(args.env.net_margin),
        net_margin_type = args.env.net_margin_type,
        item_set      = args.env.box_size_set,
        enable_rotation = args.env.rot,
        reward_lambdas  = args.reward,
        k_placement   = int(args.env.k_placement),
        k_max         = int(args.env.get('k_max', 1)),
        box_type      = 'fixed',
        fixed_items   = fixed_items,
        shuffle       = False,
        enforce_heavy_bottom = bool(args.env.get('enforce_heavy_bottom', False)),
        density_min   = float(args.env.density_min),
        density_max   = float(args.env.density_max),
        proportional_fraction = float(args.env.proportional_fraction),
        weight_min    = float(args.env.weight_min),
        weight_max    = float(args.env.weight_max),
    )
    return env


def main():
    # ── load config ────────────────────────────────────────────────
    importlib.reload(arguments_module)
    sys.argv = ['batch_test', '--config', CONFIG_FILE, '--no-cuda']
    args = arguments_module.get_args()
    args.train.algo             = args.train.algo.upper()
    args.train.step_per_collect = (args.train.num_processes *
                                   args.train.num_steps)
    set_seed(args.seed, args.cuda, args.cuda_deterministic)

    # ── build policy ───────────────────────────────────────────────
    device = torch.device('cpu')
    actor, critic = build_net(args, device)
    optim = torch.optim.Adam(
        ActorCritic(actor, critic).parameters(),
        lr=args.opt.lr, eps=args.opt.eps,
    )
    policy = MaskedPPOPolicy(
        actor=actor, critic=critic, optim=optim,
        dist_fn=CategoricalMasked,
        discount_factor=args.train.gamma,
        eps_clip=args.train.clip_param,
        advantage_normalization=False,
        vf_coef=args.loss.value,
        ent_coef=args.loss.entropy,
        gae_lambda=args.train.gae_lambda,
    )

    assert os.path.exists(CHECKPOINT), f'Checkpoint not found: {CHECKPOINT}'
    policy.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    policy.eval()

    # ── parse test cases ───────────────────────────────────────────
    assert os.path.exists(TEST_CASES_FILE), \
        f'Test cases file not found: {TEST_CASES_FILE}'
    cases = parse_test_cases(TEST_CASES_FILE)
    print(f'Loaded {len(cases)} test cases from {TEST_CASES_FILE}')
    print(f'Checkpoint : {CHECKPOINT}')
    print(f'Config     : {CONFIG_FILE}')
    print()

    # ── run all cases ──────────────────────────────────────────────
    results = []

    header = (f'{"ID":<8}  {"Items":>5}  {"RL ratio":>9}  '
              f'{"RL items":>8}  Description')
    print(header)
    print('-' * 70)

    for case_id, desc, items in cases:
        env = make_env(args, items)
        ratio, n_packed, reward = run_episode(env, policy, device)
        env.close()

        results.append((case_id, desc, len(items), ratio, n_packed, reward))

        print(f'{case_id:<8}  {len(items):>5}  {ratio:>9.4f}  '
              f'{n_packed:>8}  {desc[:45]}')

    # ── write results file ─────────────────────────────────────────
    with open(RESULTS_FILE, 'w') as f:
        f.write('BATCH TEST RESULTS\n')
        f.write('=' * 72 + '\n')
        f.write(f'Test cases file : {TEST_CASES_FILE}\n')
        f.write(f'Checkpoint      : {CHECKPOINT}\n')
        f.write(f'Config          : {CONFIG_FILE}\n')
        f.write(f'Total cases     : {len(results)}\n')
        f.write('=' * 72 + '\n\n')

        # summary stats
        ratios   = [r[3] for r in results]
        n_items  = [r[4] for r in results]
        f.write('SUMMARY STATISTICS\n')
        f.write(f'  Mean volume ratio : {np.mean(ratios):.4f}\n')
        f.write(f'  Std volume ratio  : {np.std(ratios):.4f}\n')
        f.write(f'  Min volume ratio  : {np.min(ratios):.4f}  '
                f'({results[int(np.argmin(ratios))][0]})\n')
        f.write(f'  Max volume ratio  : {np.max(ratios):.4f}  '
                f'({results[int(np.argmax(ratios))][0]})\n')
        f.write(f'  Mean items packed : {np.mean(n_items):.2f}\n')
        f.write('\n')

        # per-case table
        f.write(f'{"ID":<8}  {"n_in":>4}  {"ratio":>7}  '
                f'{"packed":>6}  {"reward":>7}  description\n')
        f.write('-' * 80 + '\n')
        for (case_id, desc, n_in, ratio, n_packed, reward) in results:
            f.write(f'{case_id:<8}  {n_in:>4}  {ratio:>7.4f}  '
                    f'{n_packed:>6}  {reward:>7.4f}  {desc}\n')

        f.write('\n' + '=' * 72 + '\n')
        f.write('COLUMN DEFINITIONS\n')
        f.write('  ID      : test case identifier\n')
        f.write('  n_in    : number of items in the input sequence\n')
        f.write('  ratio   : volume ratio achieved (= total reward)\n')
        f.write('  packed  : number of items successfully placed\n')
        f.write('  reward  : cumulative episode reward (same as ratio here)\n')
        f.write('  description : short label from the test case file\n')

    print()
    print(f'Results written to : {RESULTS_FILE}')
    print(f'Mean ratio         : {np.mean(ratios):.4f}')
    print(f'Mean items packed  : {np.mean(n_items):.2f}')


if __name__ == '__main__':
    main()
