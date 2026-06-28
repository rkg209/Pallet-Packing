"""
palletCreator.py
================
Item generators for air cargo pallet packing.
All items are tuples (l, w, h, weight) where weight is in kg.
"""

import copy
import numpy as np


class BoxCreator:
    """Abstract base: maintains a preview buffer of upcoming items."""

    def __init__(self):
        self.box_list = []

    def reset(self):
        self.box_list.clear()

    def generate_box_size(self, **kwargs):
        pass

    def preview(self, length):
        # Try once to fill; if generate_box_size() appends nothing (e.g.
        # FixedBoxCreator exhausted), we return whatever is available rather
        # than looping forever.
        if len(self.box_list) < length:
            self.generate_box_size()
        return copy.deepcopy(self.box_list[:length])

    def drop_box(self):
        self.box_list.pop(0)


class WeightedBoxCreator(BoxCreator):
    """
    Random item generator with physically-motivated weight distribution.

    Two weight modes, controlled by proportional_fraction:
      Mode A (proportional_fraction of items):
          weight = volume × random density in [density_min, density_max]
      Mode B (remaining items):
          weight drawn from a wide range loosely bounded by volume,
          capturing edge cases like dense small parts or light large crates.

    Parameters
    ----------
    box_size_set          : list of (l, w, h) tuples
    density_min           : kg per cubic unit, default 0.05
    density_max           : kg per cubic unit, default 3.0
    proportional_fraction : fraction using Mode A, default 0.65
    weight_min            : absolute minimum kg, default 0.5
    weight_max            : absolute maximum kg, default 500.0
    """

    def __init__(
        self,
        box_size_set,
        density_min=0.05,
        density_max=3.0,
        proportional_fraction=0.65,
        weight_min=0.5,
        weight_max=500.0,
    ):
        super().__init__()
        self.box_set               = box_size_set
        self.density_min           = density_min
        self.density_max           = density_max
        self.proportional_fraction = proportional_fraction
        self.weight_min            = weight_min
        self.weight_max            = weight_max

    def generate_box_size(self, **kwargs):
        l, w, h = self.box_set[np.random.randint(0, len(self.box_set))]
        self.box_list.append((l, w, h, self._sample_weight(l, w, h)))

    def _sample_weight(self, l, w, h):
        volume = l * w * h
        if np.random.random() < self.proportional_fraction:
            weight = volume * np.random.uniform(self.density_min, self.density_max)
        else:
            lo = max(self.weight_min, volume * self.density_min * 0.1)
            hi = min(self.weight_max, volume * self.density_max * 5.0)
            if lo >= hi:
                hi = lo * 2.0
            weight = np.random.uniform(lo, hi)
        return round(float(np.clip(weight, self.weight_min, self.weight_max)), 3)


class FixedBoxCreator(BoxCreator):
    """
    Deterministic creator — replays the same fixed sequence every episode.
    Used for debugging checkpoints where the optimal solution is known.

    Parameters
    ----------
    fixed_items : list of (l, w, h, weight) tuples
    """

    def __init__(self, fixed_items,  shuffle=False):
        super().__init__()
        self.fixed_items = [tuple(x) for x in fixed_items]
        self.shuffle      = shuffle
        self._idx = 0

    def reset(self):
        self.box_list.clear()
        self._idx = 0
        if self.shuffle:
            np.random.shuffle(self.fixed_items)

    def generate_box_size(self, **kwargs):
        if self._idx < len(self.fixed_items):
            self.box_list.append(self.fixed_items[self._idx])
        # self.box_list.append(self.fixed_items[self._idx % len(self.fixed_items)])
        self._idx += 1