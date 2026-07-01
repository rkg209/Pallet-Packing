from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


# ── Weight initialisation ─────────────────────────────────────────────────────

def _init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module

def init_(m):
    return _init(
        m,
        nn.init.orthogonal_,
        lambda x: nn.init.constant_(x, 0),
        nn.init.calculate_gain('leaky_relu')
    )


# ── Attention ─────────────────────────────────────────────────────────────────

class Attention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()
        self.heads    = heads
        self.head_dim = embed_size // heads
        assert self.head_dim * heads == embed_size, \
            'embed_size must be divisible by heads'
        self.values  = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys    = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.fc_out  = nn.Linear(embed_size, embed_size)

    def forward(self, query, keys, values, pad_mask=None):
        N         = query.shape[0]
        q_len     = query.shape[1]
        k_len     = keys.shape[1]
        v_len     = values.shape[1]

        q = self.queries(query.reshape(N, q_len, self.heads, self.head_dim))
        k = self.keys(keys.reshape(N, k_len, self.heads, self.head_dim))
        v = self.values(values.reshape(N, v_len, self.heads, self.head_dim))

        energy = torch.einsum('nqhd,nkhd->nhqk', [q, k])
        if pad_mask is not None:
            pad_mask = pad_mask.unsqueeze(-1).expand(N, q_len, k_len)
            pad_mask = pad_mask.unsqueeze(1).repeat(1, self.heads, 1, 1)
            energy   = energy.masked_fill(pad_mask == 0, -1e18)

        attention = torch.softmax(energy / (q.shape[-1] ** 0.5), dim=3)
        out = torch.einsum('nhql,nlhd->nqhd', [attention, v])
        return self.fc_out(out.reshape(N, q_len, self.heads * self.head_dim))


# ── Transformer Block ─────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion):
        super().__init__()
        self.attention = Attention(embed_size, heads)
        self.norm1     = nn.LayerNorm(embed_size)
        self.norm2     = nn.LayerNorm(embed_size)
        self.ff        = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, pad_mask=None):
        x   = self.dropout(self.norm1(self.attention(query, key, value, pad_mask) + query))
        out = self.dropout(self.norm2(self.ff(x) + x))
        return out


# ── Encoder Block ─────────────────────────────────────────────────────────────

class EncoderBlock(nn.Module):
    def __init__(self, embed_size, heads, forward_expansion, dropout):
        super().__init__()
        self.item_self  = TransformerBlock(embed_size, heads, dropout, forward_expansion)
        self.ems_self   = TransformerBlock(embed_size, heads, dropout, forward_expansion)
        self.ems_cross  = TransformerBlock(embed_size, heads, dropout, forward_expansion)
        self.item_cross = TransformerBlock(embed_size, heads, dropout, forward_expansion)

    def forward(self, item, ems, mask=None):
        item_out = self.item_self(item, item, item)
        ems_out  = self.ems_self(ems, ems, ems, mask)
        ems_out  = self.ems_cross(ems_out, item_out, item_out, mask)
        item_out = self.item_cross(item_out, ems_out, ems_out)
        return item_out, ems_out


# ── obs2input ─────────────────────────────────────────────────────────────────

def obs2input(
    obs: torch.Tensor,
    container_size: Sequence[int],
    k_max: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split flat pallet observation into network inputs.

    Layout:
      heightmap  : L × W
      weightmap  : L × W
      item_window: k_max × 2 × 4   (both orientations per slot)
      candidates : k_max × k_placement × 6

    Returns
    -------
    hm         : (B, 1, L, W)
    wm         : (B, 1, L, W)
    next_size  : (B, k_max*2, 4)
    placements : (B, k_max*k_placement, 6)
    """
    B    = obs.shape[0]
    L, W = container_size[0], container_size[1]
    area = L * W

    hm         = obs[:, :area].reshape(B, 1, L, W)
    wm         = obs[:, area: 2*area].reshape(B, 1, L, W)
    item_start = 2 * area
    item_len   = k_max * 2 * 4
    next_size  = obs[:, item_start: item_start + item_len].reshape(B, k_max * 2, 4)
    placements = obs[:, item_start + item_len:].reshape(B, -1, 6)

    return hm, wm, next_size, placements


# ── ShareNet ──────────────────────────────────────────────────────────────────

class ShareNet(nn.Module):
    """
    Shared backbone for actor and critic.

    Encodes the pallet state (heightmap + weightmap + item window + EMS
    candidates) into item and placement embeddings via a Packing Transformer.
    """

    def __init__(
        self,
        k_placement: int = 100,
        box_max_size: int = 5,
        container_size: Sequence[int] = (10, 10, 10),
        embed_size: int = 32,
        num_layers: int = 6,
        forward_expansion: int = 4,
        heads: int = 6,
        dropout: float = 0,
        device: Union[str, int, torch.device] = 'cpu',
        place_gen: str = 'EMS',
        is_pallet: bool = False,
        k_max: int = 1,
    ) -> None:
        super().__init__()
        self.device         = device
        self.k_placement    = k_placement
        self.container_size = container_size
        self.place_gen      = place_gen
        self.is_pallet      = is_pallet
        self.k_max          = k_max
        self.factor         = 1.0 / max(container_size)

        self.item_encoder = nn.Sequential(
            init_(nn.Linear(4, 32)),
            nn.LeakyReLU(),
            init_(nn.Linear(32, embed_size)),
        )

        self.placement_encoder = nn.Sequential(
            init_(nn.Linear(6, 32)),
            nn.LeakyReLU(),
            init_(nn.Linear(32, embed_size)),
        )

        # CNN weightmap encoder — size-agnostic via AdaptiveAvgPool2d(1)
        self.weightmap_encoder = nn.Sequential(
            nn.Conv2d(1, 8,  kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            init_(nn.Linear(16, embed_size)),
        )

        self.backbone = nn.ModuleList([
            EncoderBlock(embed_size, heads, forward_expansion, dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        obs: Union[np.ndarray, torch.Tensor],
        state: Any = None,
        mask: Union[np.ndarray, torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        if not isinstance(obs, torch.Tensor):
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

        hm, wm, next_size, placements = obs2input(
            obs, self.container_size, self.k_max
        )
        # wm is already log1p-normalised by get_normalised_weightmap(); only
        # the grid-unit channels (lengths/positions) need the size factor.
        hm, next_size, placements = hm * self.factor, next_size * self.factor, placements * self.factor

        item_emb  = self.item_encoder(next_size)
        place_emb = self.placement_encoder(placements)

        # inject weightmap context into item embeddings
        wm_emb   = self.weightmap_encoder(wm)                        # (B, embed)
        item_emb = item_emb + wm_emb.unsqueeze(1).expand_as(item_emb)

        for layer in self.backbone:
            item_emb, place_emb = layer(item_emb, place_emb, mask)

        return item_emb, place_emb, state


# ── Actor Head ────────────────────────────────────────────────────────────────

class ActorHead(nn.Module):
    """
    Scores each (item slot × orientation, EMS candidate) pair.

    Uses block-diagonal bmm to ensure item i is only scored against
    its own k_placement EMS candidates, not those of other items.
    Output shape: (B, k_max * k_placement * 2) — the flat action logits.
    """

    def __init__(
        self,
        preprocess_net: nn.Module,
        embed_size: int,
        padding_mask: bool = False,
        device: Union[str, int, torch.device] = 'cpu',
    ) -> None:
        super().__init__()
        self.padding_mask = padding_mask
        self.device       = device
        self.preprocess   = preprocess_net
        self.layer_1 = nn.Sequential(init_(nn.Linear(embed_size, embed_size)), nn.LeakyReLU())
        self.layer_2 = nn.Sequential(init_(nn.Linear(embed_size, embed_size)), nn.LeakyReLU())

    def forward(
        self,
        obs: Dict,
        state: Any = None,
        info: Dict[str, Any] = {},
    ) -> Tuple[torch.Tensor, Any]:
        B = obs.obs.shape[0]

        mask_for_attn = None
        if self.padding_mask:
            mask = torch.as_tensor(obs.mask, dtype=torch.bool, device=self.device)
            k_max = mask.shape[-1] // (2 * self.preprocess.k_placement)
            mask_for_attn = mask.reshape(
                B, k_max, 2, self.preprocess.k_placement
            ).any(dim=2).reshape(B, -1)

        item_emb, ems_emb, hidden = self.preprocess(obs.obs, state, mask_for_attn)
        item_emb = self.layer_1(item_emb)
        ems_emb  = self.layer_2(ems_emb).permute(0, 2, 1)

        full_scores = torch.bmm(item_emb, ems_emb)   # (B, k_max*2, k_max*k_placement)
        k_max       = full_scores.shape[1] // 2
        k_placement = full_scores.shape[2] // k_max

        # block-diagonal: item i scores only against its own k_placement EMSs
        valid = [
            full_scores[:, 2*i: 2*i+2, i*k_placement: (i+1)*k_placement]
            for i in range(k_max)
        ]
        logits = torch.stack(valid, dim=1).reshape(B, -1)
        return logits, hidden


# ── Critic Head ───────────────────────────────────────────────────────────────

class CriticHead(nn.Module):
    """
    Estimates state value V(s) by sum-pooling item and EMS embeddings
    and passing the joint vector through an MLP.
    """

    def __init__(
        self,
        k_placement: int,
        preprocess_net: nn.Module,
        embed_size: int,
        padding_mask: bool = False,
        device: Union[str, int, torch.device] = 'cpu',
    ) -> None:
        super().__init__()
        self.padding_mask = padding_mask
        self.device       = device
        self.preprocess   = preprocess_net
        self.k_placement  = k_placement
        self.layer_1 = nn.Sequential(init_(nn.Linear(embed_size, embed_size)), nn.LeakyReLU())
        self.layer_2 = nn.Sequential(init_(nn.Linear(embed_size, embed_size)), nn.LeakyReLU())
        self.layer_3 = nn.Sequential(
            init_(nn.Linear(2 * embed_size, embed_size)), nn.LeakyReLU(),
            init_(nn.Linear(embed_size, embed_size)),     nn.LeakyReLU(),
            init_(nn.Linear(embed_size, 1)),
        )

    def forward(
        self,
        obs: Union[np.ndarray, torch.Tensor],
        **kwargs: Any,
    ) -> torch.Tensor:
        B    = obs.shape[0]
        mask = torch.as_tensor(obs.mask, dtype=torch.bool, device=self.device)
        k_max = mask.shape[-1] // (2 * self.k_placement)
        mask = mask.reshape(B, k_max, 2, self.k_placement).any(dim=2).reshape(B, -1)

        if self.padding_mask:
            item_emb, ems_emb, _ = self.preprocess(obs.obs, mask)
        else:
            item_emb, ems_emb, _ = self.preprocess(obs.obs)

        item_emb = self.layer_1(item_emb)
        ems_emb  = self.layer_2(ems_emb)

        item_pooled = torch.sum(item_emb, dim=-2)
        ems_pooled  = torch.sum(ems_emb * mask[..., None], dim=-2)

        return self.layer_3(torch.cat([item_pooled, ems_pooled], dim=-1))