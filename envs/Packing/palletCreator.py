"""
palletCreator.py
================
Item generators for air cargo pallet packing.
All items are tuples (l, w, h, weight) where weight is in kg.
"""

import copy
from typing import List, Tuple

import numpy as np


class BoxCreator:
    """Abstract base: maintains a preview buffer of upcoming items."""

    def __init__(self) -> None:
        self.box_list = []

    def reset(self) -> None:
        self.box_list.clear()

    def generate_box_size(self, **kwargs) -> None:
        pass

    def preview(self, length: int) -> list:
        # Try once to fill; if generate_box_size() appends nothing (e.g.
        # FixedBoxCreator exhausted), we return whatever is available rather
        # than looping forever.
        if len(self.box_list) < length:
            self.generate_box_size()
        return copy.deepcopy(self.box_list[:length])

    def drop_box(self) -> None:
        self.box_list.pop(0)


class WeightedBoxCreator(BoxCreator):
    """Random item generator with a physically-motivated weight distribution.

    Two weight modes, controlled by proportional_fraction:
      Mode A (proportional_fraction of items):
          weight = volume x random density in [density_min, density_max]
      Mode B (remaining items):
          weight drawn from a wide range loosely bounded by volume,
          capturing edge cases like dense small parts or light large crates.
    """

    def __init__(
        self,
        box_size_set: List[Tuple[int, int, int]],
        density_min: float = 0.05,
        density_max: float = 3.0,
        proportional_fraction: float = 0.65,
        weight_min: float = 0.5,
        weight_max: float = 500.0,
    ) -> None:
        super().__init__()
        self.box_set               = box_size_set
        self.density_min           = density_min
        self.density_max           = density_max
        self.proportional_fraction = proportional_fraction
        self.weight_min            = weight_min
        self.weight_max            = weight_max

    def generate_box_size(self, **kwargs) -> None:
        l, w, h = self.box_set[np.random.randint(0, len(self.box_set))]
        self.box_list.append((l, w, h, self._sample_weight(l, w, h)))

    def _sample_weight(self, l: int, w: int, h: int) -> float:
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
    """Deterministic creator — replays the same fixed sequence every episode.

    Used for debugging checkpoints where the optimal solution is known.
    """

    def __init__(self, fixed_items: List[Tuple], shuffle: bool = False) -> None:
        super().__init__()
        self.fixed_items = [tuple(x) for x in fixed_items]
        self.shuffle     = shuffle
        self._idx        = 0

    def reset(self) -> None:
        self.box_list.clear()
        self._idx = 0
        if self.shuffle:
            np.random.shuffle(self.fixed_items)

    def generate_box_size(self, **kwargs) -> None:
        if self._idx < len(self.fixed_items):
            self.box_list.append(self.fixed_items[self._idx])
        self._idx += 1
