"""
compare_heuristics.py
=====================
Runs every listed greedy heuristic on all test cases in a multi-case
txt file (data/v5_test_cases.txt) using the SAME action space as the RL
agent (EMS candidates, capped at 80, same physics).

All heuristics differ only in HOW they pick among valid placements.
The RL agent picks by learned policy. These pick by a fixed rule.

Run:
    python3 eval/compare_heuristics.py

Output printed to terminal + written to results/heuristic_comparison.txt
"""

import copy
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from envs.Packing.ems import compute_ems
from omegaconf import OmegaConf

# ═══════════════════════════════════════════════════════════════════
CONFIG_FILE     = 'cfg/config_v5.yaml'
TEST_CASES_FILE = 'data/v5_test_cases.txt'
RESULTS_FILE    = 'results/heuristic_comparison.txt'
RL_RESULTS_FILE = 'results/batch_results_v5.txt'   # from eval/test_batch.py
RANDOM_SEEDS    = [0, 1, 2, 3, 4]   # for random heuristic averaging
# ═══════════════════════════════════════════════════════════════════


def load_rl_results(path):
    """Parse per-case ratio + the reported mean out of test_batch.py's output."""
    per_case, mean = {}, None
    if not os.path.exists(path):
        return per_case, mean
    with open(path) as f:
        for line in f:
            if line.strip().startswith('Mean volume ratio'):
                mean = float(line.split(':')[1].strip())
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0][:1].isalpha() and '-' in parts[0]:
                try:
                    per_case[parts[0]] = float(parts[2])
                except ValueError:
                    pass
    return per_case, mean


# ── Physics engine (same as baseline_batch.py) ────────────────────

class PhysicsEngine:
    """Heightmap-based physics engine, identical to eval/baseline.py's PhysicsEngine."""

    def __init__(self, L, W, H, m=0):
        self.L          = L
        self.W          = W
        self.H          = H
        self.m          = m
        self.heightmap  = np.zeros((L, W), dtype=np.int32)
        self.packed_vol = 0

    def is_stable(self, sx, sy, px, py, pz):
        if pz == 0:
            return True
        sup = sum(
            1
            for x in range(px, px + sx)
            for y in range(py, py + sy)
            if self.heightmap[x][y] == pz
        )
        return sup >= sx * sy * 0.5

    def check(self, sx, sy, sz, px, py):
        m = self.m
        if px < m or py < m:
            return -1
        if px + sx > self.L - m or py + sy > self.W - m:
            return -1
        pz = int(self.heightmap[px:px+sx, py:py+sy].max())
        if pz + sz > self.H:
            return -1
        if not self.is_stable(sx, sy, px, py, pz):
            return -1
        return pz

    def place(self, sx, sy, sz, px, py, pz):
        self.heightmap[px:px+sx, py:py+sy] = np.maximum(
            self.heightmap[px:px+sx, py:py+sy], pz + sz
        )
        self.packed_vol += sx * sy * sz

    def volume_ratio(self):
        return self.packed_vol / (self.L * self.W * self.H)


# ── EMS candidate generator (identical to RL env) ─────────────────

def get_placements(engine, l, w, h, k=80):
    """Feasible (sx, sy, px, py, pz) placements for item (l, w, h), capped at k EMS candidates."""
    m = engine.m
    all_ems = compute_ems(copy.deepcopy(engine.heightmap), container_h=engine.H)
    adj, seen = [], set()
    for x1, y1, z1, x2, y2, z2 in all_ems:
        ax1 = max(x1, m)
        ay1 = max(y1, m)
        ax2 = min(x2, engine.L - m)
        ay2 = min(y2, engine.W - m)
        if ax2 <= ax1 or ay2 <= ay1:
            continue
        key = (ax1, ay1, z1, ax2, ay2, z2)
        if key not in seen:
            seen.add(key)
            adj.append([ax1, ay1, z1, ax2, ay2, z2])
    adj.sort(key=lambda e: (e[2], e[1], e[0]))
    if len(adj) > k:
        adj = adj[:k]

    valid = []
    for orient in range(2):
        sx, sy = (l, w) if orient == 0 else (w, l)
        for ems in adj:
            ex1, ey1 = int(ems[0]), int(ems[1])
            if ems[3] - ems[0] < sx or ems[4] - ems[1] < sy:
                continue
            if ems[5] - ems[2] < h:
                continue
            pz = engine.check(sx, sy, h, ex1, ey1)
            if pz >= 0:
                valid.append((sx, sy, ex1, ey1, pz))
    return valid


# ══════════════════════════════════════════════════════════════════
# HEURISTICS
# Each takes (engine, placements, l, w, h, L, W, H) and returns the
# chosen placement tuple (sx, sy, px, py, pz).
# ══════════════════════════════════════════════════════════════════

def h_lowest_z(engine, placements, l, w, h, L, W, H):
    """
    Lowest-z first (best-fit height).
    Pack as low as possible. Tiebreak: smallest y, then smallest x.
    The classic 'bottom-left-front' rule from bin-packing literature.
    """
    return min(placements, key=lambda p: (p[4], p[3], p[2]))


def h_highest_z(engine, placements, l, w, h, L, W, H):
    """
    Highest-z first (worst-fit height).
    Stack as high as possible — opposite of lowest_z.
    Tends to spread items vertically, leaving floor space open.
    Usually performs poorly; useful as a lower reference.
    """
    return min(placements, key=lambda p: (-p[4], -p[3], -p[2]))


def h_max_contact(engine, placements, l, w, h, L, W, H):
    """
    Maximum surface contact.
    Prefer placements touching the floor or a pallet wall.
    More contact = more stable physically and more compact visually.
    """
    def contact(p):
        sx, sy, px, py, pz = p
        floor = sx * sy if pz == 0 else 0
        wx1 = sy * h if px == 0 else 0
        wx2 = sy * h if px + sx == L else 0
        wy1 = sx * h if py == 0 else 0
        wy2 = sx * h if py + sy == W else 0
        return -(floor + wx1 + wx2 + wy1 + wy2)
    return min(placements, key=contact)


def h_min_heightmap_std(engine, placements, l, w, h, L, W, H):
    """
    Minimum heightmap standard deviation after placement (flattest top).
    Simulate each placement, compute resulting heightmap std.
    Flat top = easier stacking = better long-run utilisation.
    Most expensive per step (O(n_placements * L * W)).
    """
    best     = None
    best_std = float('inf')
    for p in placements:
        sx, sy, px, py, pz = p
        hm = engine.heightmap.copy()
        hm[px:px+sx, py:py+sy] = np.maximum(hm[px:px+sx, py:py+sy], pz+h)
        s = hm.std()
        if s < best_std:
            best_std = s
            best     = p
    return best


def h_max_support(engine, placements, l, w, h, L, W, H):
    """
    Maximum base support.
    Prefer placements where more of the item's base is directly supported.
    More support = more physically stable = less likely to create voids.
    """
    def support(p):
        sx, sy, px, py, pz = p
        if pz == 0:
            return -(sx * sy)
        sup = sum(
            1
            for x in range(px, px + sx)
            for y in range(py, py + sy)
            if engine.heightmap[x][y] == pz
        )
        return -sup
    return min(placements, key=support)


def h_corner_bias(engine, placements, l, w, h, L, W, H):
    """
    Corner bias (Manhattan distance from origin).
    Prefer placements close to corner (0,0) at low height.
    Packs items compactly into one corner rather than spreading.
    """
    return min(placements, key=lambda p: (p[4], p[2]+p[3]))


def h_random(engine, placements, l, w, h, L, W, H):
    """
    Random valid EMS placement.
    No rule — pick uniformly at random from all valid (EMS, orient) pairs.
    Same action space as RL; zero intelligence.
    Averaged over multiple seeds to reduce variance.
    """
    return random.choice(placements)


def h_last_ems(engine, placements, l, w, h, L, W, H):
    """
    Last EMS (highest index after sorting by z, y, x).
    Picks the EMS with highest z, furthest back and right.
    Tends to build 'towers' rather than layers.
    """
    return max(placements, key=lambda p: (p[4], p[3], p[2]))


def h_min_wasted_floor(engine, placements, l, w, h, L, W, H):
    """
    Minimum wasted floor area.
    After placement, count floor cells still at height 0.
    Prefer the placement that leaves least empty floor.
    Encourages filling the bottom layer before stacking.
    """
    best       = None
    best_waste = float('inf')
    for p in placements:
        sx, sy, px, py, pz = p
        hm = engine.heightmap.copy()
        hm[px:px+sx, py:py+sy] = np.maximum(hm[px:px+sx, py:py+sy], pz+h)
        waste = int((hm == 0).sum())
        if waste < best_waste:
            best_waste = waste
            best       = p
    return best


# ── Run one episode ───────────────────────────────────────────────

def run_episode(items, L, W, H, heuristic_fn, seed=None):
    """Pack items in order onto an (L, W, H) pallet using heuristic_fn; return volume ratio."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    engine = PhysicsEngine(L, W, H)
    for item in items:
        l, w, h = int(item[0]), int(item[1]), int(item[2])
        placements = get_placements(engine, l, w, h)
        if not placements:
            break
        chosen = heuristic_fn(engine, placements, l, w, h, L, W, H)
        sx, sy, px, py, pz = chosen
        engine.place(sx, sy, h, px, py, pz)
    return engine.volume_ratio()


# ── Test-case parser ──────────────────────────────────────────────

def parse_test_cases(path):
    """Parse a multi-case test file into a list of (case_id, desc, items) tuples."""
    cases = []
    current_id    = None
    current_items = []
    current_desc  = ''

    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('#'):
                text = line[1:].strip()
                ft = text.split(':')[0].strip() if ':' in text else ''
                if (ft.startswith('TC-') or
                        (len(ft) >= 4 and ft[0] == 'V' and ft[1].isalpha() and ft[2] == '-')):
                    if current_id and current_items:
                        cases.append((current_id, current_desc, current_items))
                    current_id = ft
                    current_desc = (text.split(':')[1].strip()
                                    if ':' in text else text).split('|')[0].strip()
                    current_items = []
                continue
            parts = line.split()
            if len(parts) == 4:
                try:
                    current_items.append((int(parts[0]), int(parts[1]),
                                          int(parts[2]), float(parts[3])))
                except ValueError:
                    pass

    if current_id and current_items:
        cases.append((current_id, current_desc, current_items))
    return cases


# ── Main ─────────────────────────────────────────────────────────

def main():
    assert os.path.exists(CONFIG_FILE), f'Config not found: {CONFIG_FILE}'
    assert os.path.exists(TEST_CASES_FILE), f'Test cases file not found: {TEST_CASES_FILE}'

    cfg = OmegaConf.load(CONFIG_FILE)
    L   = int(cfg.env.pallet_size[0])
    W   = int(cfg.env.pallet_size[1])
    H   = int(cfg.env.max_H)

    cases = parse_test_cases(TEST_CASES_FILE)
    n     = len(cases)
    print(f'Loaded {n} test cases from {TEST_CASES_FILE}')
    print(f'Pallet: {L}×{W}×{H}')
    print()

    # heuristics to compare
    heuristics = [
        ('H1  lowest_z',        h_lowest_z,           1),
        ('H2  highest_z',       h_highest_z,          1),
        ('H3  max_contact',     h_max_contact,        1),
        ('H4  min_hm_std',      h_min_heightmap_std,  1),
        ('H5  max_support',     h_max_support,        1),
        ('H6  corner_bias',     h_corner_bias,        1),
        ('H7  last_ems',        h_last_ems,           1),
        ('H8  min_wasted_floor',h_min_wasted_floor,   1),
        ('H9  random(5x avg)',  h_random,             len(RANDOM_SEEDS)),
    ]

    all_scores = {}   # name -> list of per-case scores

    for name, fn, n_runs in heuristics:
        case_scores = []
        for _, _, items in cases:
            if n_runs == 1:
                s = run_episode(items, L, W, H, fn)
            else:
                s = np.mean([run_episode(items, L, W, H, fn, seed=sd)
                             for sd in RANDOM_SEEDS])
            case_scores.append(s)
        all_scores[name] = case_scores

    # ── print summary table ───────────────────────────────────────
    print(f'{"Heuristic":<26}  {"Mean":>7}  {"Std":>7}  {"Min":>7}  {"Max":>7}  Description')
    print('-' * 95)

    desc_map = {
        'H1  lowest_z':         'Best-fit height — pack low (tiebreak: y, x)',
        'H2  highest_z':        'Worst-fit height — stack high',
        'H3  max_contact':      'Max surface contact with floor/walls',
        'H4  min_hm_std':       'Minimise heightmap std (flattest top)',
        'H5  max_support':      'Maximise base support cells',
        'H6  corner_bias':      'Prefer placements nearest corner (0,0)',
        'H7  last_ems':         'Pick last EMS (highest z, furthest back)',
        'H8  min_wasted_floor': 'Minimise remaining empty floor cells',
        'H9  random(5x avg)':   'Uniform random EMS pick (5-seed average)',
    }

    sorted_h = sorted(all_scores.items(), key=lambda x: np.mean(x[1]))

    for name, scores in sorted_h:
        m, s = np.mean(scores), np.std(scores)
        print(f'{name:<26}  {m:>7.4f}  {s:>7.4f}  '
              f'{min(scores):>7.4f}  {max(scores):>7.4f}  '
              f'{desc_map.get(name,"")}')

    rl, rl_mean = load_rl_results(RL_RESULTS_FILE)

    print()
    if rl_mean is not None:
        print(f'RL agent mean (from {RL_RESULTS_FILE}): {rl_mean:.4f}')
    else:
        print(f'RL agent results not found at {RL_RESULTS_FILE} '
              f'— run eval/test_batch.py with the same config/test cases first.')

    # ── per-case breakdown ────────────────────────────────────────
    print()
    print(f'{"ID":<8}', end='')
    for name, _, _ in heuristics:
        short = name.split()[1][:8]
        print(f'  {short:>8}', end='')
    print('  RL')
    print('-' * (12 + 10 * len(heuristics) + 6))

    for i, (cid, desc, _) in enumerate(cases):
        print(f'{cid:<8}', end='')
        for name, _, _ in heuristics:
            print(f'  {all_scores[name][i]:>8.4f}', end='')
        rl_val = rl.get(cid)
        print(f'  {rl_val:.4f}' if rl_val is not None else '     N/A')

    # ── write file ────────────────────────────────────────────────
    with open(RESULTS_FILE, 'w') as f:
        f.write('HEURISTIC COMPARISON RESULTS\n')
        f.write('=' * 72 + '\n')
        f.write(f'Test cases : {TEST_CASES_FILE}\n')
        f.write(f'Pallet     : {L}×{W}×{H}\n')
        f.write('Action space: EMS candidates (same as RL, capped at 80)\n')
        f.write('Physics    : same stability rule (>=50% base support)\n')
        f.write('=' * 72 + '\n\n')
        f.write('SUMMARY (sorted by mean, ascending)\n')
        f.write(f'{"Heuristic":<26}  {"Mean":>7}  {"Std":>7}  '
                f'{"Min":>7}  {"Max":>7}\n')
        f.write('-' * 60 + '\n')
        for name, scores in sorted_h:
            f.write(f'{name:<26}  {np.mean(scores):>7.4f}  {np.std(scores):>7.4f}  '
                    f'{min(scores):>7.4f}  {max(scores):>7.4f}\n')
        if rl_mean is not None:
            f.write(f'\n  RL agent mean: {rl_mean:.4f}\n')

    print()
    print(f'Results written to {RESULTS_FILE}')
    print()
    print('INTERPRETATION')
    print('  All heuristics use the same EMS action space as the RL agent.')
    print('  The only difference is HOW the placement is chosen.')
    print('  H9 (random) is the zero-intelligence baseline — no rule at all.')
    print('  Any heuristic near H9 score is essentially random.')
    print('  Use the heuristic closest to RL mean as the fair greedy baseline.')


if __name__ == '__main__':
    main()
