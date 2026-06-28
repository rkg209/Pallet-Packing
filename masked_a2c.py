# adapted from https://github.com/thu-ml/tianshou/issues/742
from typing import Any, Dict, List, Optional, Type, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tianshou.data import Batch, ReplayBuffer, to_torch_as
from tianshou.policy import A2CPolicy


class MaskedA2CPolicy(A2CPolicy):
    """
    A2C policy with action masking support.
    Passes the binary mask from the observation to the masked
    categorical distribution so invalid actions get zero probability.
    """

    def __init__(
        self,
        actor: torch.nn.Module,
        critic: torch.nn.Module,
        optim: torch.optim.Optimizer,
        dist_fn: Type[torch.distributions.Distribution],
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: Optional[float] = None,
        gae_lambda: float = 0.95,
        max_batchsize: int = 256,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            actor, critic, optim, dist_fn,
            vf_coef, ent_coef, max_grad_norm,
            gae_lambda, max_batchsize, **kwargs
        )

    def forward(
        self,
        batch: Batch,
        state: Optional[Union[dict, Batch, np.ndarray]] = None,
        **kwargs: Any,
    ) -> Batch:
        logits, hidden = self.actor(batch.obs, state=state)
        mask = torch.FloatTensor(batch.obs.mask).to(logits.device)
        dist = self.dist_fn(logits=logits, masks=mask)
        if self._deterministic_eval and not self.training:
            act = dist.logits.argmax(-1)
        else:
            act = dist.sample()
        return Batch(logits=logits, act=act, state=hidden, dist=dist)

    def _compute_returns(
        self, batch: Batch, buffer: ReplayBuffer, indices: np.ndarray
    ) -> Batch:
        v_s, v_s_ = [], []
        with torch.no_grad():
            for minibatch in batch.split(self._batch, shuffle=False, merge_last=True):
                v_s.append(self.critic(minibatch.obs.obs))
                v_s_.append(self.critic(minibatch.obs_next.obs))
        batch.v_s = torch.cat(v_s, dim=0).flatten()
        v_s  = batch.v_s.cpu().numpy()
        v_s_ = torch.cat(v_s_, dim=0).flatten().cpu().numpy()
        if self._rew_norm:
            v_s  = v_s  * np.sqrt(self.ret_rms.var + self._eps)
            v_s_ = v_s_ * np.sqrt(self.ret_rms.var + self._eps)
        unnormalized_returns, advantages = self.compute_episodic_return(
            batch, buffer, indices, v_s_, v_s,
            gamma=self._gamma, gae_lambda=self._lambda
        )
        if self._rew_norm:
            batch.returns = unnormalized_returns / np.sqrt(self.ret_rms.var + self._eps)
            self.ret_rms.update(unnormalized_returns)
        else:
            batch.returns = unnormalized_returns
        batch.returns = to_torch_as(batch.returns, batch.v_s)
        batch.adv     = to_torch_as(advantages,    batch.v_s)
        return batch

    def learn(
        self, batch: Batch, batch_size: int, repeat: int, **kwargs: Any
    ) -> Dict[str, List[float]]:
        losses, actor_losses, vf_losses, ent_losses = [], [], [], []
        for _ in range(repeat):
            for minibatch in batch.split(batch_size, merge_last=True):
                dist       = self(minibatch).dist
                log_prob   = dist.log_prob(minibatch.act)
                log_prob   = log_prob.reshape(len(minibatch.adv), -1).transpose(0, 1)
                actor_loss = -(log_prob * minibatch.adv).mean()
                vf_loss    = F.mse_loss(
                    minibatch.returns,
                    self.critic(minibatch.obs.obs).flatten()
                )
                ent_loss   = dist.entropy().mean()
                loss       = actor_loss + self._weight_vf * vf_loss - self._weight_ent * ent_loss
                self.optim.zero_grad()
                loss.backward()
                if self._grad_norm:
                    nn.utils.clip_grad_norm_(
                        self._actor_critic.parameters(), max_norm=self._grad_norm
                    )
                self.optim.step()
                actor_losses.append(actor_loss.item())
                vf_losses.append(vf_loss.item())
                ent_losses.append(ent_loss.item())
                losses.append(loss.item())
        return {
            'loss':       losses,
            'loss/actor': actor_losses,
            'loss/vf':    vf_losses,
            'loss/ent':   ent_losses,
        }