"""
baseline.py
===========
Three packing baselines for comparison against the RL agent.

All three use the same physics as PalletContainer / PalletEnv:
  - Only 2 orientations: (l×w) or (w×l) footprint — h is always vertical
  - Gravity: pos_z = max height in the item's footprint region
  - Stability: >= 50% of base cells must have heightmap == pos_z
  - Floor placement always stable
  - Net margin respected
  - No weight / CoG / net-stability constraints

Metric: volume ratio = total packed volume / pallet volume

─────────────────────────────────────────────────────
Baseline 1 — Greedy (online)
  Same information as the RL agent: one item at a time.
  Candidate positions: every (x, y) on a unit grid within the pallet.
  For each candidate position and both orientations, checks gravity +
  stability + boundary. Picks the position with lowest z (stack as low
  as possible), tiebreak: lowest y, then lowest x.
  No EMS, no library — pure heightmap scan.

Baseline 2 — py3dbp online
  Still one item at a time, but uses py3dbp's geometry and collision
  detection instead of a heightmap scan.
  Maintains a set of "extreme points" — corners generated after each
  placement — as candidate origins for the next item.
  Tries both valid orientations at every extreme point, applies our
  gravity + stability constraints, picks lowest (z, y, x).

Baseline 3 — py3dbp offline (oracle upper-bound)
  Sees ALL items upfront before placing anything — unfair advantage.
  Uses py3dbp's global bin-packing solver, restricted to our 2
  orientations. Solution is replayed through the physics engine so
  the reported ratio is honest under our constraints.
─────────────────────────────────────────────────────

Usage
-----
  python3 eval/baseline.py                                    # config.yaml + data/input.txt
  python3 eval/baseline.py --input data/input.txt
  python3 eval/baseline.py --config cfg/config.yaml --input data/input.txt
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from omegaconf import OmegaConf


# ══════════════════════════════════════════════════════════════════════════════
# Shared physics engine
# ══════════════════════════════════════════════════════════════════════════════

class PhysicsEngine:
    """
    Heightmap-based physics engine mirroring PalletContainer exactly.
    Tracks where items are placed and enforces all active constraints.
    """

    def __init__(self, L, W, H, net_margin=0):
        self.L          = L
        self.W          = W
        self.H          = H
        self.m          = net_margin          # rim exclusion (0 in current config)
        self.heightmap  = np.zeros((L, W), dtype=np.int32)
        self.packed_vol = 0

    def is_stable(self, sx, sy, px, py, pz):
        """>=50% of the item's base cells must be at exactly height pz."""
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
        """
        Validate placement of item (sx, sy, sz) at grid position (px, py).
        Returns resolved pos_z >= 0 if valid, -1 otherwise.
        """
        m = self.m
        if px < m or py < m:                              return -1
        if px + sx > self.L - m:                         return -1
        if py + sy > self.W - m:                         return -1
        pz = int(self.heightmap[px: px + sx, py: py + sy].max())
        if pz + sz > self.H:                             return -1
        if not self.is_stable(sx, sy, px, py, pz):      return -1
        return pz

    def place(self, sx, sy, sz, px, py, pz):
        """Commit a validated placement and update the heightmap."""
        self.heightmap[px: px + sx, py: py + sy] = np.maximum(
            self.heightmap[px: px + sx, py: py + sy], pz + sz
        )
        self.packed_vol += sx * sy * sz

    def volume_ratio(self):
        return self.packed_vol / (self.L * self.W * self.H)


# ══════════════════════════════════════════════════════════════════════════════
# Baseline 1 — Greedy heightmap scan (online)
# ══════════════════════════════════════════════════════════════════════════════

def greedy(items, L, W, H, net_margin=0):
    """
    Online greedy packer using a direct heightmap scan.

    For each item, every (px, py) position on the unit grid is tried
    for both orientations. The placement with the lowest resolved pos_z
    is chosen (stack as low as possible). Tiebreaks: lowest py, lowest px.

    No EMS, no external library — pure numpy heightmap logic.
    """
    engine = PhysicsEngine(L, W, H, net_margin)
    m = net_margin

    for item in items:
        l, w, h = int(item[0]), int(item[1]), int(item[2])

        best       = None
        best_score = (float('inf'),) * 3    # (pz, py, px)

        for orient in range(2):
            sx, sy = (l, w) if orient == 0 else (w, l)
            for px in range(m, L - m - sx + 1):
                for py in range(m, W - m - sy + 1):
                    pz = engine.check(sx, sy, h, px, py)
                    if pz < 0:
                        continue
                    score = (pz, py, px)
                    if score < best_score:
                        best_score = score
                        best = (sx, sy, px, py, pz)

        if best is None:
            break    # no valid placement — same as mask-zero termination in RL

        sx, sy, px, py, pz = best
        engine.place(sx, sy, h, px, py, pz)

    return engine.volume_ratio()


# ══════════════════════════════════════════════════════════════════════════════
# Baseline 2 — py3dbp online (extreme-point packer)
# ══════════════════════════════════════════════════════════════════════════════

def py3dbp_online(items, L, W, H, net_margin=0):
    """
    Online packer using py3dbp geometry + our physics constraints.

    Approach (from the md guide):
      - Maintain a set of extreme points — candidate origins for the next item.
      - Initially: {(margin, margin, 0)}.
      - After each placement at (px, py, pz) with footprint (sx, sy) and
        height sz, three new extreme points are added:
          (px + sx, py, pz)   — right edge
          (px, py + sy, pz)   — back edge
          (px, py, pz + sz)   — top face
      - Points outside the pallet or below existing heightmap are pruned.

    For each incoming item, every extreme point × 2 orientations is tried.
    py3dbp's intersect() handles collision detection between already-placed
    py3dbp Item objects. Our PhysicsEngine enforces gravity (pos_z must equal
    heightmap max in footprint) and stability (>=50% base support).

    Picks the placement with lowest (pz, py, px).
    """
    try:
        from py3dbp import Item
        from py3dbp.auxiliary_methods import intersect
        from py3dbp.constants import RotationType
    except ImportError:
        print('  [ERROR] py3dbp not installed — run: pip install py3dbp')
        return 0.0

    VALID_RTS = [RotationType.RT_WHD, RotationType.RT_DHW]
    # py3dbp Item(name, width, height, depth):
    #   RT_WHD: dim = (l, h, w) -> footprint l×w  (no rotation)
    #   RT_DHW: dim = (w, h, l) -> footprint w×l  (90° rotation)
    # Both keep h as vertical — our 2-orientation constraint.

    m            = net_margin
    engine       = PhysicsEngine(L, W, H, m)
    placed_py3   = []                          # py3dbp Item objects (for intersect)
    extreme_pts  = {(m, m, 0)}                 # candidate placement origins

    for idx, item in enumerate(items):
        l, w, h = int(item[0]), int(item[1]), int(item[2])

        best       = None
        best_score = (float('inf'),) * 3

        for rt in VALID_RTS:
            for (px, py, pz) in extreme_pts:
                # build py3dbp item with chosen rotation
                py3_item = Item(str(idx), l, h, w, 0)
                py3_item.rotation_type = rt
                # py3dbp position: [width_axis, height_axis, depth_axis] = [x, z, y]
                py3_item.position = [px, pz, py]

                d  = py3_item.get_dimension()
                sx = int(d[0]);  sh = int(d[1]);  sy = int(d[2])

                # boundary + margin
                if px + sx > L - m or py + sy > W - m:  continue
                if px < m or py < m:                      continue
                # height limit
                if pz + sh > H:                           continue
                # collision with already-placed items
                if any(intersect(py3_item, p) for p in placed_py3): continue
                # gravity: pz must equal actual heightmap max in footprint
                actual_pz = int(engine.heightmap[px: px + sx, py: py + sy].max())
                if pz != actual_pz:                       continue
                # stability (>=50%)
                if not engine.is_stable(sx, sy, px, py, pz): continue

                score = (pz, py, px)
                if score < best_score:
                    best_score = score
                    best = (py3_item, px, py, pz, sx, sy, sh)

        if best is None:
            break    # no valid placement found

        py3_item, px, py, pz, sx, sy, sh = best
        placed_py3.append(py3_item)
        engine.place(sx, sy, sh, px, py, pz)

        # add new extreme points and prune
        new_pts = {(px + sx, py, pz), (px, py + sy, pz), (px, py, pz + sh)}
        extreme_pts |= new_pts
        extreme_pts = {
            (cx, cy, cz)
            for (cx, cy, cz) in extreme_pts
            if m <= cx <= L - m and m <= cy <= W - m and cz < H
        }

    return engine.volume_ratio()


# ══════════════════════════════════════════════════════════════════════════════
# Baseline 3 — py3dbp offline (oracle upper-bound)
# ══════════════════════════════════════════════════════════════════════════════

def py3dbp_offline(items, L, W, H, net_margin=0):
    """
    Offline packer using py3dbp's global solver.

    ALL items are known upfront — this is an unfair oracle advantage over the
    RL agent and both online baselines. It gives the theoretical upper-bound.

    Restricted to our 2 valid rotation types (RT_WHD and RT_DHW).
    After py3dbp assigns positions, the solution is replayed through
    PhysicsEngine so the reported ratio is honest under our constraints.
    """
    try:
        from py3dbp import Packer, Bin, Item
        from py3dbp.constants import RotationType
    except ImportError:
        print('  [ERROR] py3dbp not installed — run: pip install py3dbp')
        return 0.0

    m      = net_margin
    eff_L  = L - 2 * m      # usable pallet dimensions after margin
    eff_W  = W - 2 * m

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

    # Sort bottom-up for replay
    fitted = sorted(
        bin_.items,
        key=lambda it: (float(it.position[1]), float(it.position[2]), float(it.position[0]))
    )

    engine = PhysicsEngine(L, W, H, m)

    for it in fitted:
        idx   = int(it.name)
        orig  = items[idx]
        l, w  = int(orig[0]), int(orig[1])
        h     = int(orig[2])

        # py3dbp position: [width_axis, height_axis, depth_axis] = [x, z, y]
        # (z from py3dbp is discarded — pz_check below re-resolves it from our heightmap)
        px = int(float(it.position[0])) + m   # offset back by margin
        py = int(float(it.position[2])) + m

        d  = it.get_dimension()
        sx = int(float(d[0]))
        sy = int(float(d[2]))

        pz_check = engine.check(sx, sy, h, px, py)
        if pz_check >= 0:
            engine.place(sx, sy, h, px, py, pz_check)

    return engine.volume_ratio()


# ══════════════════════════════════════════════════════════════════════════════
# Input / config helpers
# ══════════════════════════════════════════════════════════════════════════════

def read_input_file(path):
    """Parse input.txt — same format as test.py: l w h weight per line."""
    items = []
    with open(path) as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.split('#')[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(
                    f'Line {lineno}: expected "l w h weight", got: {raw.rstrip()}'
                )
            items.append((int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])))
    return items


def load_config(config_path):
    """Extract pallet dims, net margin, and fixed_items (if any) from a config YAML."""
    cfg         = OmegaConf.load(config_path)
    L, W        = int(cfg.env.pallet_size[0]), int(cfg.env.pallet_size[1])
    H           = int(cfg.env.max_H)
    net_margin  = int(cfg.env.net_margin)
    fixed_items = None
    if cfg.env.get('fixed_items') is not None:
        fixed_items = [(int(x[0]), int(x[1]), int(x[2]), float(x[3]))
                       for x in cfg.env.fixed_items]
    return L, W, H, net_margin, fixed_items


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Pallet packing baselines')
    parser.add_argument('--config', default='cfg/config.yaml', help='Config file')
    parser.add_argument('--input',  default='data/input.txt',  help='input.txt path')
    cli = parser.parse_args()

    L, W, H, net_margin, fixed_from_cfg = load_config(cli.config)

    if os.path.exists(cli.input):
        items  = read_input_file(cli.input)
        source = cli.input
    elif fixed_from_cfg:
        items  = fixed_from_cfg
        source = 'config.yaml fixed_items'
    else:
        print('No input.txt found and no fixed_items in config. Exiting.')
        sys.exit(1)

    pallet_vol     = L * W * H
    item_vol_total = sum(int(it[0]) * int(it[1]) * int(it[2]) for it in items)

    # ── header ────────────────────────────────────────────────────────────
    print('=' * 58)
    print('  Pallet Packing — Baseline Comparison')
    print('=' * 58)
    print(f'  Config       : {cli.config}')
    print(f'  Items from   : {source}')
    print(f'  Pallet       : {L} × {W} × {H}   (volume = {pallet_vol})')
    print(f'  Net margin   : {net_margin}')
    print('  Orientations : 2   (0° and 90° around z-axis)')
    print('  Stability    : >= 50% base support')
    print()
    print(f'  {"#":<4} {"l":>5} {"w":>5} {"h":>5}   {"vol":>6}')
    print(f'  {"-" * 32}')
    for i, it in enumerate(items, 1):
        v = int(it[0]) * int(it[1]) * int(it[2])
        print(f'  {i:<4} {it[0]:>5} {it[1]:>5} {it[2]:>5}   {v:>6}')
    print(f'  {"-" * 32}')
    print(f'  {"Total item vol":>20} : {item_vol_total}')
    print(f'  {"Theoretical max":>20} : {item_vol_total / pallet_vol:.4f}'
          f'  (if all items fit perfectly)')
    print()

    # ── run baselines ─────────────────────────────────────────────────────
    print('  Running Greedy (online) ...')
    g_ratio = greedy(items, L, W, H, net_margin)

    print('  Running py3dbp online ...')
    po_ratio = py3dbp_online(items, L, W, H, net_margin)

    print('  Running py3dbp offline ...')
    pf_ratio = py3dbp_offline(items, L, W, H, net_margin)

    # ── results ───────────────────────────────────────────────────────────
    print()
    print('=' * 58)
    print(f'  {"Method":<30} {"Volume ratio":>12}')
    print(f'  {"-" * 44}')
    print(f'  {"Greedy — online":<30} {g_ratio:>12.4f}')
    print(f'  {"py3dbp — online":<30} {po_ratio:>12.4f}')
    print(f'  {"py3dbp — offline (oracle)":<30} {pf_ratio:>12.4f}')
    print('=' * 58)
    print()
    print('  Greedy (online)    — heightmap scan, one item at a time.')
    print('  py3dbp (online)    — extreme-point packer, one item at a time.')
    print('  py3dbp (offline)   — global solver, sees all items upfront.')
    print()
    print('  Online methods have the same information as the RL agent.')
    print('  Offline is an oracle upper-bound — not a fair comparison.')


if __name__ == '__main__':
    main()
