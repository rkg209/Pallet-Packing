"""
palletEnv.py
============
Gymnasium environment for air cargo pallet packing with k-lookahead.

The agent sees a window of up to k_max items simultaneously and selects
which item to place, at which EMS candidate, in which orientation.

Action encoding (flat integer):
    item_idx = action // (k_placement * 2)
    orient   = (action % (k_placement * 2)) // k_placement
    ems_idx  = (action % (k_placement * 2)) % k_placement

Observation layout (flat float32 vector):
    heightmap  : L × W
    weightmap  : L × W  (normalised)
    item_window: k_max × 2 × 4  (both orientations per slot, zero-padded)
    candidates : k_max × k_placement × 6

k_lookahead is sampled uniformly from [1, k_max] each episode so the
policy learns to handle all window sizes during training.
"""

import random
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .palletContainer import PalletContainer
from .palletCreator import FixedBoxCreator, WeightedBoxCreator

try:
    from render import VTKRender
except ImportError:
    VTKRender = None


class PalletEnv(gym.Env):
    """Gym env (id 'PalletPack-v1') wrapping PalletContainer with a k-lookahead item window."""

    def __init__(
        self,
        pallet_size=(20, 20),
        max_H=15,
        pallet_tare=120.0,
        max_gross_weight=6804.0,
        net_margin=2,
        net_margin_type='absolute',
        item_set=None,
        enable_rotation=True,
        reward_lambdas=None,
        k_placement=80,
        k_max=1,
        enforce_heavy_bottom=False,
        density_min=0.05,
        density_max=3.0,
        proportional_fraction=0.65,
        weight_min=0.5,
        weight_max=500.0,
        box_type='random',
        fixed_items=None,
        shuffle=False,  # default off; ts_train.py passes args.env.shuffle explicitly
        is_render=False,
        is_hold_on=False,
        **kwargs
    ):
        super().__init__()

        assert item_set is not None, 'item_set must be provided'

        self.pallet_size          = list(pallet_size)
        self.max_H                = max_H
        self.pallet_tare          = pallet_tare
        self.max_gross_weight     = max_gross_weight
        self.net_margin           = net_margin
        self.net_margin_type      = net_margin_type
        self.can_rotate           = enable_rotation
        self.k_placement          = k_placement
        self.k_max                = k_max
        self.enforce_heavy_bottom = enforce_heavy_bottom

        # reward weights
        lam = reward_lambdas or {}
        self.lam_flat = float(lam.get('lambda_flat',         0.05))
        self.lam_wo   = float(lam.get('lambda_weight_order', 0.02))
        self.lam_cog  = float(lam.get('lambda_cog',          0.02))

        # item creator
        if box_type == 'fixed' and fixed_items is not None:
            self.box_creator = FixedBoxCreator(fixed_items, shuffle=shuffle)
        else:
            self.box_creator = WeightedBoxCreator(
                box_size_set=item_set,
                density_min=density_min,
                density_max=density_max,
                proportional_fraction=proportional_fraction,
                weight_min=weight_min,
                weight_max=weight_max,
            )

        # container and window state — also fully reinitialised in reset()
        self.container   = self._make_container()
        self.k_lookahead = k_max
        self.item_window = [None] * k_max
        self.candidates  = np.zeros((k_max, k_placement, 6), dtype=np.float32)
        self.render_box  = None

        if is_render:
            if VTKRender is None:
                print('Warning: VTK not installed, rendering disabled')
            else:
                self.renderer = VTKRender(
                    list(pallet_size) + [max_H],
                    auto_render=not is_hold_on
                )

        self._set_space()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _make_container(self):
        return PalletContainer(
            pallet_size=self.pallet_size,
            max_H=self.max_H,
            pallet_tare=self.pallet_tare,
            max_gross_weight=self.max_gross_weight,
            net_margin=self.net_margin,
            net_margin_type=self.net_margin_type,
            rotation=self.can_rotate,
            enforce_heavy_bottom=self.enforce_heavy_bottom,
        )

    # ── Space ─────────────────────────────────────────────────────────────────

    def _set_space(self):
        L, W = self.pallet_size
        obs_len = (
            L * W                              +  # heightmap
            L * W                              +  # weightmap
            self.k_max * 2 * 4                 +  # item window
            self.k_max * self.k_placement * 6     # EMS candidates
        )
        n_actions = self.k_max * self.k_placement * 2
        self.action_space = spaces.Discrete(n_actions)
        self.observation_space = spaces.Dict({
            'obs':  spaces.Box(
                low=0,
                high=max(self.pallet_size + [self.max_H]),
                shape=(obs_len,),
                dtype=np.float32
            ),
            'mask': spaces.MultiBinary(n_actions)
        })

    # ── Window management ─────────────────────────────────────────────────────

    def _fill_window(self):
        """Fill None slots up to k_lookahead; beyond that keep None."""
        for i in range(self.k_lookahead):
            if self.item_window[i] is None:
                self.box_creator.generate_box_size()
                items = self.box_creator.preview(1)
                if items:
                    self.item_window[i] = items[0]

    def _drop_item(self, slot_idx):
        """Remove placed item, shift window left, refill last active slot."""
        self.box_creator.drop_box()
        for i in range(slot_idx, self.k_lookahead - 1):
            self.item_window[i] = self.item_window[i + 1]
        self.item_window[self.k_lookahead - 1] = None
        self.box_creator.generate_box_size()
        items = self.box_creator.preview(1)
        if items:
            self.item_window[self.k_lookahead - 1] = items[0]
        for i in range(self.k_lookahead, self.k_max):
            self.item_window[i] = None

    # ── Observation ───────────────────────────────────────────────────────────

    @property
    def cur_observation(self):
        hmap = self.container.heightmap.reshape(-1).astype(np.float32)
        wmap = self.container.get_normalised_weightmap().reshape(-1)

        self.candidates = np.zeros(
            (self.k_max, self.k_placement, 6), dtype=np.float32
        )
        item_parts, cand_parts, mask_parts = [], [], []

        for i in range(self.k_max):
            item = self.item_window[i]
            if item is not None:
                l, w, h, weight = item
                placements, mask_i = self.container.candidate_from_EMS(
                    next_box=item, max_n=self.k_placement
                )
                n = min(len(placements), self.k_placement)
                if n > 0:
                    self.candidates[i, :n] = placements[:n]
                item_parts.append(
                    np.array([[l, w, h, weight], [w, l, h, weight]],
                             dtype=np.float32).reshape(-1)
                )
                cand_parts.append(self.candidates[i].reshape(-1))
                mask_parts.append(mask_i.reshape(-1))
            else:
                item_parts.append(np.zeros(8, dtype=np.float32))
                cand_parts.append(np.zeros(self.k_placement * 6, dtype=np.float32))
                mask_parts.append(np.zeros(self.k_placement * 2, dtype=np.float32))

        obs       = np.concatenate([hmap, wmap] + item_parts + cand_parts)
        flat_mask = np.concatenate(mask_parts).astype(np.float32)
        return {'obs': obs, 'mask': flat_mask}

    # ── Reward ────────────────────────────────────────────────────────────────

    def _compute_reward(self, placed):
        total_vol = self.pallet_size[0] * self.pallet_size[1] * self.max_H
        r_vol  = (placed.size_x * placed.size_y * placed.size_z) / total_vol
        r_flat = max(0.0, 1.0 - self.container.get_height_std() * 10.0)

        p_wo = 0.0
        if not self.enforce_heavy_bottom and placed.pos_z > 0:
            avg = self.container._avg_support_weight(
                placed.pos_x, placed.pos_y,
                placed.size_x, placed.size_y,
                placed.pos_z
            )
            if avg not in (float('inf'), 0.0) and placed.weight > avg:
                p_wo = min(1.0, placed.weight / avg - 1.0)

        p_cog = self.container.get_cog_offset()
        return float(r_vol + self.lam_flat * r_flat
                     - self.lam_wo * p_wo - self.lam_cog * p_cog)

    # ── Action decoding ───────────────────────────────────────────────────────

    def _idx_to_pos(self, action):
        per_item  = self.k_placement * 2
        item_idx  = action // per_item
        remainder = action % per_item
        orient    = remainder // self.k_placement
        ems_idx   = remainder % self.k_placement

        pos  = [int(self.candidates[item_idx, ems_idx, c]) for c in range(3)]
        l, w, h, weight = self.item_window[item_idx]
        # dim stays unrotated: PalletContainer.place_box swaps to (w, l) itself
        # when rot_flag is set — rotating here too would rotate twice.
        dim = [l, w, h, weight]
        render_dim = [w, l, h] if orient == 1 else [l, w, h]
        self.render_box = [render_dim, pos]
        return pos, orient, dim, item_idx

    # ── Gym interface ─────────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.k_lookahead = random.randint(1, self.k_max)
        self.box_creator.reset()
        self.container   = self._make_container()
        self.candidates  = np.zeros(
            (self.k_max, self.k_placement, 6), dtype=np.float32
        )
        self.item_window = [None] * self.k_max
        self._fill_window()
        return self.cur_observation, {}

    def step(self, action):
        pos, rot, dim, item_idx = self._idx_to_pos(action)

        if not self.container.place_box(tuple(dim), pos, rot):
            return self.cur_observation, 0.0, True, False, self._get_info()

        placed = self.container.boxes[-1]
        reward = self._compute_reward(placed)
        self._drop_item(item_idx)
        obs  = self.cur_observation
        done = self._check_done(obs['mask'])
        return obs, reward, done, False, self._get_info()

    def _check_done(self, flat_mask):
        if not flat_mask.any():
            return True
        active = [it for it in self.item_window if it is not None]
        if active:
            if (self.container.total_weight + min(it[3] for it in active)
                    > self.container.max_payload):
                return True
        return False

    def _get_info(self):
        stable, _ = self.container.check_net_stability()
        return {
            'counter':      len(self.container.boxes),
            'ratio':        self.container.get_volume_ratio(),
            'weight_ratio': self.container.get_weight_ratio(),
            'cog_offset':   self.container.get_cog_offset(),
            'height_std':   self.container.get_height_std(),
            'net_stable':   float(stable),
        }

    def render(self):
        if hasattr(self, 'renderer') and self.render_box is not None:
            self.renderer.add_item(self.render_box[0], self.render_box[1])

    def seed(self, s=None):
        np.random.seed(s)
        random.seed(s)
