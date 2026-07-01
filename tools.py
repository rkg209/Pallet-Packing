import os
import random

import numpy as np
import torch
from gymnasium.envs.registration import register


def registration_envs() -> None:
    """Register the pallet-packing gym environment under id 'PalletPack-v1'."""
    register(
        id='PalletPack-v1',
        entry_point='envs.Packing:PalletEnv',
    )


def set_seed(seed: int, cuda: bool = False, cuda_deterministic: bool = False):
    """Set random seed across all RNG sources for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if cuda and torch.cuda.is_available() and cuda_deterministic:
        torch.backends.cudnn.enabled       = True
        torch.backends.cudnn.benchmark     = False
        torch.backends.cudnn.deterministic = True


class CategoricalMasked(torch.distributions.Categorical):
    """Categorical distribution with action masking.

    Invalid actions (mask=0) have their logits set to -1e18 so they receive
    near-zero probability after softmax.
    """

    def __init__(self, probs=None, logits=None, validate_args=None, masks=None):
        self.device = logits.device
        self.masks  = masks if masks is not None else []
        if len(self.masks) == 0:
            super().__init__(probs, logits, validate_args)
        else:
            self.masks = masks.type(torch.BoolTensor).to(self.device)
            logits     = torch.where(
                self.masks, logits,
                torch.tensor(-1e18).to(self.device)
            )
            super().__init__(probs, logits, validate_args)

    def entropy(self):
        """Zero out entropy contributions from masked-out actions."""
        if len(self.masks) == 0:
            return super().entropy()
        p_log_p = torch.where(
            self.masks,
            self.logits * self.probs,
            torch.tensor(0.0).to(self.device)
        )
        return -p_log_p.sum(-1)
