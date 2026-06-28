"""
palletContainer.py
==================
Self-contained pallet physics for air cargo pallet packing.

Responsibilities:
  - Heightmap tracking and item placement
  - Physical stability checking (≥50% base support, convex hull)
  - EMS candidate generation with net margin
  - Weightmap tracking and normalisation
  - Weight constraints and payload limit
  - Centre of gravity tracking
  - Heavy-bottom hard constraint (optional)
  - Post-episode net stability metrics
"""

import copy
import numpy as np
from scipy.spatial import ConvexHull
from matplotlib.path import Path

from .ems import compute_ems
from .box import Box


class PalletContainer:
    """
    Parameters
    ----------
    pallet_size : list [L, W]
    max_H : int
    pallet_tare : float          weight of empty pallet (kg)
    max_gross_weight : float     maximum total weight including tare (kg)
    net_margin : int or float    exclusion zone at pallet rim
    net_margin_type : str        'absolute' (grid units) or 'percentage'
    rotation : bool              allow 90° rotation of items
    enforce_heavy_bottom : bool
        True  — items heavier than their support are masked out (hard constraint)
        False — weight ordering handled only as a soft reward penalty
    """

    def __init__(
        self,
        pallet_size,
        max_H,
        pallet_tare=120.0,
        max_gross_weight=6804.0,
        net_margin=3,
        net_margin_type='absolute',
        rotation=True,
        enforce_heavy_bottom=False,
    ):
        L, W = int(pallet_size[0]), int(pallet_size[1])

        self.pallet_L         = L
        self.pallet_W         = W
        self.max_H            = max_H
        self.can_rotate       = rotation
        self.pallet_tare      = pallet_tare
        self.max_gross_weight = max_gross_weight
        self.max_payload      = max_gross_weight - pallet_tare
        self.enforce_heavy_bottom = enforce_heavy_bottom

        if net_margin_type == 'percentage':
            self.net_margin = max(1, int(min(L, W) * net_margin / 100.0))
        else:
            self.net_margin = int(net_margin)

        # pallet centre for CoG
        self.pallet_cx = L / 2.0
        self.pallet_cy = W / 2.0

        # state — also initialised in reset()
        self.heightmap       = np.zeros((L, W), dtype=np.int32)
        self.weightmap       = np.zeros((L, W), dtype=np.float32)
        self.boxes           = []
        self.rot_flags       = []
        self.total_weight    = 0.0
        self._min_box_weight = float('inf')
        self.candidates      = []

    # ── Reset ─────────────────────────────────────────────────────────────

    def reset(self):
        L, W = self.pallet_L, self.pallet_W
        self.heightmap       = np.zeros((L, W), dtype=np.int32)
        self.weightmap       = np.zeros((L, W), dtype=np.float32)
        self.boxes           = []
        self.rot_flags       = []
        self.total_weight    = 0.0
        self._min_box_weight = float('inf')
        self.candidates      = []

    # ── Heightmap ─────────────────────────────────────────────────────────

    @staticmethod
    def update_heightmap(plain, box):
        """Return a new heightmap with box's footprint raised to its top face."""
        plain = copy.deepcopy(plain)
        x1, x2 = box.pos_x, box.pos_x + box.size_x
        y1, y2 = box.pos_y, box.pos_y + box.size_y
        new_h  = max(np.max(plain[x1:x2, y1:y2]), box.pos_z + box.size_z)
        plain[x1:x2, y1:y2] = new_h
        return plain

    # ── Stability ─────────────────────────────────────────────────────────

    def is_stable(self, dimension, position):
        """
        True if the item at (position) with (dimension) is physically stable.

        Floor items are always stable. Elevated items need either:
          - More than 50% of base cells directly supported, OR
          - Centre of gravity within the convex hull of support points.
        """
        if position[2] == 0:
            return True

        x1 = position[0]
        x2 = x1 + dimension[0] - 1
        y1 = position[1]
        y2 = y1 + dimension[1] - 1
        z  = position[2]

        # support points: cells at exactly height z directly below the item
        points = [
            [x, y]
            for x in range(x1, x2 + 1)
            for y in range(y1, y2 + 1)
            if self.heightmap[x][y] == z
        ]

        # fast path: >=50% supported
        if len(points) == 0:
            return False
        
        if len(points) >= dimension[0] * dimension[1] * 0.5:
            return True
        

        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

        if len(points) == 1:
            return False

        if len(points) == 2:
            return self._on_segment(points[0], points[1], center)

        # convex hull test
        pts = np.array(points)
        try:
            hull = ConvexHull(pts)
            return Path(pts[hull.vertices]).contains_point(center)
        except Exception:
            # collinear points — fall back to segment test
            lo = min(points, key=lambda p: (p[0], p[1]))
            hi = max(points, key=lambda p: (p[0], p[1]))
            return self._on_segment(lo, hi, center)

    @staticmethod
    def _on_segment(p1, p2, q):
        """True if point q lies on segment p1-p2."""
        return (
            (q[0] - p1[0]) * (p2[1] - p1[1]) == (p2[0] - p1[0]) * (q[1] - p1[1])
            and min(p1[0], p2[0]) <= q[0] <= max(p1[0], p2[0])
            and min(p1[1], p2[1]) <= q[1] <= max(p1[1], p2[1])
        )

    # ── check_box ─────────────────────────────────────────────────────────

    def check_box(self, box_size, pos_xy):
        """
        Check if box_size fits at pos_xy on the current heightmap.
        Returns pos_z if valid, -1 otherwise.
        """
        bx, by, bz = box_size[0], box_size[1], box_size[2]

        if (pos_xy[0] + bx > self.pallet_L or
                pos_xy[1] + by > self.pallet_W):
            return -1

        pos_z = int(self.heightmap[
            pos_xy[0]: pos_xy[0] + bx,
            pos_xy[1]: pos_xy[1] + by
        ].max())

        if pos_z + bz > self.max_H:
            return -1

        if not self.is_stable(box_size, [pos_xy[0], pos_xy[1], pos_z]):
            return -1

        return pos_z

    # ── Placement ─────────────────────────────────────────────────────────

    def place_box(self, box_size, pos, rot_flag):
        """
        Place item on the pallet.

        Parameters
        ----------
        box_size : tuple (l, w, h, weight)
        pos      : list  [x, y, z]
        rot_flag : int   0 = no rotation, 1 = 90° rotation

        Returns True on success, False if placement is invalid.
        """
        l, w, h = box_size[0], box_size[1], box_size[2]
        weight  = box_size[3] if len(box_size) == 4 else 0.0

        size_x, size_y = (w, l) if rot_flag else (l, w)

        new_h = self.check_box([size_x, size_y, h], [pos[0], pos[1]])
        if new_h == -1:
            return False

        placed = Box(size_x, size_y, h, pos[0], pos[1], pos[2], weight=weight)
        self.boxes.append(placed)
        self.rot_flags.append(rot_flag)
        self._min_box_weight  = min(self._min_box_weight, weight)
        self.heightmap        = self.update_heightmap(self.heightmap, placed)
        self.total_weight    += weight
        self._update_weightmap(placed)
        return True

    # ── Weightmap ─────────────────────────────────────────────────────────

    def _update_weightmap(self, placed):
        """Distribute item weight uniformly across its footprint cells."""
        area = placed.size_x * placed.size_y
        per_cell = placed.weight / max(1, area)
        x1, x2 = placed.pos_x, placed.pos_x + placed.size_x
        y1, y2 = placed.pos_y, placed.pos_y + placed.size_y
        self.weightmap[x1:x2, y1:y2] += per_cell

    def get_normalised_weightmap(self):
        """
        Weightmap normalised for network input.
        Divides by mean uniform density, then applies log(1+x) compression.
        Returns np.ndarray shape (L, W) float32.
        """
        area         = self.pallet_L * self.pallet_W
        mean_density = self.max_payload / area
        if mean_density <= 0:
            return np.zeros((self.pallet_L, self.pallet_W), dtype=np.float32)
        return np.log1p(self.weightmap / mean_density).astype(np.float32)

    # ── EMS Candidate Generation ──────────────────────────────────────────

    def candidate_from_EMS(self, next_box, max_n):
        """
        Generate feasible EMS candidates respecting net margin.

        Parameters
        ----------
        next_box : tuple (l, w, h, weight)
        max_n    : int   maximum candidates to return

        Returns
        -------
        candidates : np.ndarray (N, 6)
        mask       : np.ndarray (2, max_n)  orient × ems_idx
        """
        l, w, h     = next_box[0], next_box[1], next_box[2]
        item_weight = next_box[3] if len(next_box) == 4 else 0.0
        m           = self.net_margin

        all_ems = compute_ems(
            copy.deepcopy(self.heightmap),
            container_h=self.max_H
        )

        # clip each EMS to the net-margin inner rectangle, drop if degenerate
        adjusted, seen = [], set()
        for x1, y1, z1, x2, y2, z2 in all_ems:
            ax1, ay1 = max(x1, m),                   max(y1, m)
            ax2, ay2 = min(x2, self.pallet_L - m),   min(y2, self.pallet_W - m)
            if ax2 <= ax1 or ay2 <= ay1:
                continue
            key = (ax1, ay1, z1, ax2, ay2, z2)
            if key not in seen:
                seen.add(key)
                adjusted.append([ax1, ay1, z1, ax2, ay2, z2])

        adjusted.sort(key=lambda e: (e[2], e[1], e[0]))
        if len(adjusted) > max_n:
            adjusted = adjusted[:max_n]

        mask = np.zeros((2, max_n), dtype=np.int8)
        orients_to_check = range(2) if self.can_rotate else range(1)
        for orient in orients_to_check:
            bx, by = (l, w) if orient == 0 else (w, l)
            for idx, ems in enumerate(adjusted):
                if self._check_ems([bx, by, h], item_weight, ems) > -1:
                    mask[orient, idx] = 1

        self.candidates = adjusted
        if not adjusted:
            return np.zeros((0, 6), dtype=np.float32), mask
        return np.array(adjusted, dtype=np.float32), mask

    def _check_ems(self, box_size, item_weight, ems):
        """
        Feasibility check for one (item, EMS, orientation) triple.

        Checks (cheapest first):
          1. EMS large enough
          2. Within pallet boundary
          3. Outside net margin zone
          4. Gravity — resolve pos_z from heightmap
          5. Height limit
          6. Payload weight limit
          7. Physical stability (≥50% base support)
          8. Heavy-bottom constraint (when enforce_heavy_bottom=True)

        Returns pos_z ≥ 0 if feasible, -1 otherwise.
        """
        bx, by, bz = box_size
        m          = self.net_margin

        # 1 — EMS large enough
        if ems[3]-ems[0] < bx or ems[4]-ems[1] < by or ems[5]-ems[2] < bz:
            return -1

        # 2 — within boundary
        if ems[0]+bx > self.pallet_L or ems[1]+by > self.pallet_W:
            return -1

        # 3 — net margin
        if (ems[0] < m or ems[1] < m or
                ems[0]+bx > self.pallet_L-m or
                ems[1]+by > self.pallet_W-m):
            return -1

        # 4 — gravity
        pos_z = int(self.heightmap[
            int(ems[0]): int(ems[0])+bx,
            int(ems[1]): int(ems[1])+by
        ].max())

        # 5 — height limit
        if pos_z + bz > self.max_H:
            return -1

        # 6 — payload
        if self.total_weight + item_weight > self.max_payload:
            return -1

        # 7 — stability
        if not self.is_stable([bx, by, bz], [int(ems[0]), int(ems[1]), pos_z]):
            return -1

        # 8 — heavy-bottom (optional hard constraint)
        if self.enforce_heavy_bottom and pos_z > 0:
            if item_weight > self._min_box_weight:
                avg = self._avg_support_weight(
                    int(ems[0]), int(ems[1]), bx, by, pos_z
                )
                if avg != float('inf') and avg > 0 and item_weight > avg:
                    return -1

        return pos_z

    def _avg_support_weight(self, x, y, bx, by, pos_z):
        """
        Mean weight of items whose top face directly supports position (x,y,z).
        Returns inf if no items below (floor placement).
        """
        if pos_z == 0:
            return float('inf')
        total, count = 0.0, 0
        for b in self.boxes:
            if b.pos_z + b.size_z != pos_z:
                continue
            if (min(x+bx, b.pos_x+b.size_x) > max(x, b.pos_x) and
                    min(y+by, b.pos_y+b.size_y) > max(y, b.pos_y)):
                total += b.weight
                count += 1
        return total / count if count > 0 else float('inf')

    # ── Metrics ───────────────────────────────────────────────────────────

    def get_volume_ratio(self):
        """Packed volume / total pallet volume."""
        packed = sum(b.size_x * b.size_y * b.size_z for b in self.boxes)
        total  = self.pallet_L * self.pallet_W * self.max_H
        return packed / total if total > 0 else 0.0

    def get_weight_ratio(self):
        """Total cargo weight / max payload."""
        return self.total_weight / self.max_payload if self.max_payload > 0 else 0.0

    def get_cog_offset(self):
        """
        Normalised horizontal CoG offset from pallet centre.
        0.0 = perfectly centred, 1.0 = at corner.
        """
        if not self.boxes or self.total_weight == 0:
            return 0.0
        cx = sum(b.weight * (b.pos_x + b.size_x / 2.0) for b in self.boxes) / self.total_weight
        cy = sum(b.weight * (b.pos_y + b.size_y / 2.0) for b in self.boxes) / self.total_weight
        offset     = np.sqrt((cx - self.pallet_cx)**2 + (cy - self.pallet_cy)**2)
        max_offset = np.sqrt(self.pallet_cx**2 + self.pallet_cy**2)
        return float(offset / max_offset) if max_offset > 0 else 0.0

    def get_height_std(self):
        """Normalised heightmap std dev. 0.0 = flat top."""
        if not self.boxes:
            return 0.0
        return float(self.heightmap.std() / self.max_H)

    def check_net_stability(self):
        """
        Post-episode stability check for cargo net tying.
        Returns (is_stable: bool, reason: str).
        """
        for b in self.boxes:
            if b.pos_z == 0:
                continue
            x1, x2 = b.pos_x, b.pos_x + b.size_x
            y1, y2 = b.pos_y, b.pos_y + b.size_y
            supported = int(np.sum(self.heightmap[x1:x2, y1:y2] >= b.pos_z))
            if supported < b.size_x * b.size_y * 0.5:
                return False, 'unstable_item'
        if self.get_cog_offset() > 0.4:
            return False, 'cog_too_far'
        if self.get_height_std() > 0.5:
            return False, 'uneven_top'
        return True, 'stable'