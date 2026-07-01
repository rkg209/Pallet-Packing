"""
baseline_batch.py
=================
Runs all three baselines (Greedy, py3dbp online, py3dbp offline) on every
test case in a multi-case .txt file (data/v3_test_cases.txt or
data/v5_test_cases.txt) and writes a compact results file.

CONFIGURE THE THREE VARIABLES BELOW, then run:
    python3 eval/baseline_batch.py

Output: a plain-text results file you can hand directly to Claude for
report analysis alongside the RL test_batch.py results.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from omegaconf import OmegaConf

# ═══════════════════════════════════════════════════════════════════
# CONFIGURE HERE
# ═══════════════════════════════════════════════════════════════════

CONFIG_FILE     = 'cfg/config.yaml'
TEST_CASES_FILE = 'data/v3_test_cases.txt'    # ← or data/v5_test_cases.txt
RESULTS_FILE    = 'results/baseline_results_v3.txt' # output file

# ═══════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════
# Physics engine  (identical to baseline.py)
# ══════════════════════════════════════════════════════════════════

class PhysicsEngine:
    """Heightmap-based physics engine, identical to eval/baseline.py's PhysicsEngine."""

    def __init__(self, L, W, H, net_margin=0):
        self.L         = L
        self.W         = W
        self.H         = H
        self.m         = net_margin
        self.heightmap = np.zeros((L, W), dtype=np.int32)
        self.packed_vol = 0

    def is_stable(self, sx, sy, px, py, pz):
        if pz == 0:
            return True
        supported = sum(
            1
            for x in range(px, px + sx)
            for y in range(py, py + sy)
            if self.heightmap[x][y] == pz
        )
        return supported >= sx * sy * 0.5

    def check(self, sx, sy, sz, px, py):
        m = self.m
        if px < m or py < m:              return -1
        if px + sx > self.L - m:          return -1
        if py + sy > self.W - m:          return -1
        pz = int(self.heightmap[px: px + sx, py: py + sy].max())
        if pz + sz > self.H:              return -1
        if not self.is_stable(sx, sy, px, py, pz): return -1
        return pz

    def place(self, sx, sy, sz, px, py, pz):
        self.heightmap[px: px + sx, py: py + sy] = np.maximum(
            self.heightmap[px: px + sx, py: py + sy], pz + sz
        )
        self.packed_vol += sx * sy * sz

    def volume_ratio(self):
        return self.packed_vol / (self.L * self.W * self.H)


# ══════════════════════════════════════════════════════════════════
# Baseline 1 — Greedy (online)
# ══════════════════════════════════════════════════════════════════

def greedy(items, L, W, H, net_margin=0):
    """
    Heightmap-based greedy packer — pure heightmap scan, no EMS.

    For each incoming item, scans every (px, py) position on the unit grid
    for both orientations and picks the placement that minimises the
    heightmap standard deviation after placement (flattest top surface).

    Flat top = more uniform stacking surface = better long-run utilisation.

    This is a fair comparison to the RL agent because:
      - Uses only the heightmap, not EMS candidates (EMS is GOPT-specific)
      - One item at a time (online, same as RL)
      - No training or learned parameters
    """
    engine = PhysicsEngine(L, W, H, net_margin)
    m = net_margin

    for item in items:
        l, w, h = int(item[0]), int(item[1]), int(item[2])

        best       = None
        best_score = float('inf')

        for orient in range(2):
            sx, sy = (l, w) if orient == 0 else (w, l)
            for px in range(m, L - m - sx + 1):
                for py in range(m, W - m - sy + 1):
                    pz = engine.check(sx, sy, h, px, py)
                    if pz < 0:
                        continue
                    # simulate placement and measure heightmap std
                    hm = engine.heightmap.copy()
                    hm[px: px + sx, py: py + sy] = np.maximum(
                        hm[px: px + sx, py: py + sy], pz + h
                    )
                    score = float(hm.std())
                    if score < best_score:
                        best_score = score
                        best = (sx, sy, px, py, pz)

        if best is None:
            break    # no valid placement — same as mask-zero termination in RL

        sx, sy, px, py, pz = best
        engine.place(sx, sy, h, px, py, pz)

    return engine.volume_ratio()


def py3dbp_online(items, L, W, H, net_margin=0):
    """Extreme-point online packer via py3dbp; see eval/baseline.py for the full writeup."""
    try:
        from py3dbp import Item
        from py3dbp.auxiliary_methods import intersect
        from py3dbp.constants import RotationType
    except ImportError:
        print('  [ERROR] py3dbp not installed — run: pip install py3dbp')
        return 0.0

    VALID_RTS = [RotationType.RT_WHD, RotationType.RT_DHW]
    m         = net_margin
    engine    = PhysicsEngine(L, W, H, m)
    placed_py3 = []
    extreme_pts = {(m, m, 0)}

    for idx, item in enumerate(items):
        l, w, h = int(item[0]), int(item[1]), int(item[2])
        best       = None
        best_score = (float('inf'),) * 3

        for rt in VALID_RTS:
            for (px, py, pz) in extreme_pts:
                py3_item = Item(str(idx), l, h, w, 0)
                py3_item.rotation_type = rt
                py3_item.position = [px, pz, py]
                d  = py3_item.get_dimension()
                sx = int(d[0]); sh = int(d[1]); sy = int(d[2])
                if px + sx > L - m or py + sy > W - m: continue
                if px < m or py < m:                    continue
                if pz + sh > H:                         continue
                if any(intersect(py3_item, p) for p in placed_py3): continue
                actual_pz = int(engine.heightmap[px: px + sx, py: py + sy].max())
                if pz != actual_pz:                     continue
                if not engine.is_stable(sx, sy, px, py, pz): continue
                score = (pz, py, px)
                if score < best_score:
                    best_score = score
                    best = (py3_item, px, py, pz, sx, sy, sh)

        if best is None:
            break
        py3_item, px, py, pz, sx, sy, sh = best
        placed_py3.append(py3_item)
        engine.place(sx, sy, sh, px, py, pz)
        new_pts = {(px + sx, py, pz), (px, py + sy, pz), (px, py, pz + sh)}
        extreme_pts |= new_pts
        extreme_pts = {
            (cx, cy, cz)
            for (cx, cy, cz) in extreme_pts
            if m <= cx <= L - m and m <= cy <= W - m and cz < H
        }

    return engine.volume_ratio()


# ══════════════════════════════════════════════════════════════════
# Baseline 3 — py3dbp offline (oracle)
# ══════════════════════════════════════════════════════════════════

def py3dbp_offline(items, L, W, H, net_margin=0):
    """Global-solver oracle via py3dbp; see eval/baseline.py for the full writeup."""
    try:
        from py3dbp import Packer, Bin, Item
        from py3dbp.constants import RotationType
    except ImportError:
        print('  [ERROR] py3dbp not installed — run: pip install py3dbp')
        return 0.0

    m     = net_margin
    eff_L = L - 2 * m
    eff_W = W - 2 * m

    packer = Packer()
    bin_   = Bin('pallet', eff_L, H, eff_W, 999999)
    packer.add_bin(bin_)

    for idx, item in enumerate(items):
        l, w, h = int(item[0]), int(item[1]), int(item[2])
        packer.add_item(Item(str(idx), l, h, w, 0))

    original_all     = RotationType.ALL
    RotationType.ALL = [RotationType.RT_WHD, RotationType.RT_DHW]
    packer.pack(bigger_first=True, distribute_items=False, number_of_decimals=0)
    RotationType.ALL = original_all

    if not bin_.items:
        return 0.0

    fitted = sorted(
        bin_.items,
        key=lambda it: (float(it.position[1]), float(it.position[2]),
                        float(it.position[0]))
    )

    engine = PhysicsEngine(L, W, H, m)
    for it in fitted:
        idx  = int(it.name)
        orig = items[idx]
        l, w = int(orig[0]), int(orig[1])
        h    = int(orig[2])
        # z from py3dbp is discarded — pz_check below re-resolves it from our heightmap
        px = int(float(it.position[0])) + m
        py = int(float(it.position[2])) + m
        d  = it.get_dimension()
        sx = int(float(d[0]))
        sy = int(float(d[2]))
        pz_check = engine.check(sx, sy, h, px, py)
        if pz_check >= 0:
            engine.place(sx, sy, h, px, py, pz_check)

    return engine.volume_ratio()


# ══════════════════════════════════════════════════════════════════
# Test-case file parser  (same as batch_test.py)
# ══════════════════════════════════════════════════════════════════

def parse_test_cases(path):
    """
    Parse a multi-case test file into a list of (case_id, desc, items).
    A new case begins on a comment line whose first token is TC-XX or VX-XX.
    """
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
                first_token = text.split(':')[0].strip() if ':' in text else ''
                is_header = (
                    first_token.startswith('TC-') or
                    (len(first_token) >= 4 and first_token[0] == 'V'
                     and first_token[1].isalpha() and first_token[2] == '-')
                )
                if is_header:
                    if current_id and current_items:
                        cases.append((current_id, current_desc, current_items))
                    current_id   = first_token
                    current_desc = (text.split(':')[1].strip()
                                    if ':' in text else text)
                    current_desc = current_desc.split('|')[0].strip()
                    current_items = []
                continue

            parts = line.split()
            if len(parts) == 4:
                try:
                    item = (int(parts[0]), int(parts[1]),
                            int(parts[2]), float(parts[3]))
                    current_items.append(item)
                except ValueError:
                    pass

    if current_id and current_items:
        cases.append((current_id, current_desc, current_items))

    return cases


def load_config(config_path):
    """Extract pallet dims and net margin from a config YAML."""
    cfg        = OmegaConf.load(config_path)
    L, W       = int(cfg.env.pallet_size[0]), int(cfg.env.pallet_size[1])
    H          = int(cfg.env.max_H)
    net_margin = int(cfg.env.net_margin)
    return L, W, H, net_margin


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main():
    # ── load pallet geometry from config ──────────────────────────
    assert os.path.exists(CONFIG_FILE), f'Config not found: {CONFIG_FILE}'
    L, W, H, net_margin = load_config(CONFIG_FILE)

    # ── parse test cases ──────────────────────────────────────────
    assert os.path.exists(TEST_CASES_FILE), \
        f'Test cases file not found: {TEST_CASES_FILE}'
    cases = parse_test_cases(TEST_CASES_FILE)

    print(f'Loaded {len(cases)} test cases from {TEST_CASES_FILE}')
    print(f'Pallet : {L}×{W}×{H}   net_margin={net_margin}')
    print()

    header = (f'{"ID":<8}  {"n":>3}  {"Greedy":>8}  '
              f'{"py3 on":>8}  {"py3 off":>9}  description')
    sep    = '-' * 72
    print(header)
    print(sep)

    results = []

    for case_id, desc, items in cases:
        g  = greedy(items,       L, W, H, net_margin)
        po = py3dbp_online(items,  L, W, H, net_margin)
        pf = py3dbp_offline(items, L, W, H, net_margin)
        results.append((case_id, desc, len(items), g, po, pf))

        print(f'{case_id:<8}  {len(items):>3}  {g:>8.4f}  '
              f'{po:>8.4f}  {pf:>9.4f}  {desc[:40]}')

    # ── write results file ────────────────────────────────────────
    g_vals  = [r[3] for r in results]
    po_vals = [r[4] for r in results]
    pf_vals = [r[5] for r in results]

    with open(RESULTS_FILE, 'w') as f:
        f.write('BATCH BASELINE RESULTS\n')
        f.write('=' * 72 + '\n')
        f.write(f'Test cases file : {TEST_CASES_FILE}\n')
        f.write(f'Config          : {CONFIG_FILE}\n')
        f.write(f'Pallet          : {L}×{W}×{H}   net_margin={net_margin}\n')
        f.write(f'Total cases     : {len(results)}\n')
        f.write('=' * 72 + '\n\n')

        f.write('SUMMARY STATISTICS\n')
        for label, vals in [('Greedy', g_vals),
                             ('py3dbp online', po_vals),
                             ('py3dbp offline', pf_vals)]:
            f.write(f'  {label:<16}  mean={np.mean(vals):.4f}  '
                    f'std={np.std(vals):.4f}  '
                    f'min={np.min(vals):.4f}  '
                    f'max={np.max(vals):.4f}\n')
        f.write('\n')

        f.write(f'{"ID":<8}  {"n":>3}  {"greedy":>8}  '
                f'{"py3_on":>8}  {"py3_off":>9}  description\n')
        f.write('-' * 80 + '\n')
        for (case_id, desc, n, g, po, pf) in results:
            f.write(f'{case_id:<8}  {n:>3}  {g:>8.4f}  '
                    f'{po:>8.4f}  {pf:>9.4f}  {desc}\n')

        f.write('\n' + '=' * 72 + '\n')
        f.write('COLUMN DEFINITIONS\n')
        f.write('  ID       : test case identifier\n')
        f.write('  n        : number of items in the input sequence\n')
        f.write('  greedy   : greedy online heightmap scan (volume ratio)\n')
        f.write('  py3_on   : py3dbp online extreme-point packer\n')
        f.write('  py3_off  : py3dbp offline oracle (sees all items upfront)\n')

    print()
    print(sep)
    print(f'Results written to : {RESULTS_FILE}')
    print()
    print('SUMMARY')
    print(f'  {"Method":<18}  {"Mean":>8}  {"Std":>8}  {"Min":>8}  {"Max":>8}')
    print(f'  {"-"*52}')
    for label, vals in [('Greedy',        g_vals),
                         ('py3dbp online', po_vals),
                         ('py3dbp offline', pf_vals)]:
        print(f'  {label:<18}  {np.mean(vals):>8.4f}  {np.std(vals):>8.4f}  '
              f'{np.min(vals):>8.4f}  {np.max(vals):>8.4f}')


if __name__ == '__main__':
    main()
