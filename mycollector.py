import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Union

import gymnasium as gym
import numpy as np
import torch

from tianshou.data import Batch, ReplayBuffer, VectorReplayBuffer, to_numpy, Collector
from tianshou.env import BaseVectorEnv
from tianshou.policy import BasePolicy


class PackCollector(Collector):
    """
    Tianshou Collector extended for pallet packing.

    Tracks standard RL metrics plus pallet-specific episode metrics:
    ratio, counter, weight_ratio, cog_offset, height_std, net_stable.
    These are read from the info dict returned by PalletEnv._get_info().
    """

    def __init__(
        self,
        policy: BasePolicy,
        env: Union[gym.Env, BaseVectorEnv],
        buffer: Optional[ReplayBuffer] = None,
        preprocess_fn: Optional[Callable[..., Batch]] = None,
        exploration_noise: bool = False,
    ) -> None:
        super().__init__(policy, env, buffer, preprocess_fn, exploration_noise)

    def collect(
        self,
        n_step: Optional[int] = None,
        n_episode: Optional[int] = None,
        random: bool = False,
        render: Optional[float] = None,
        no_grad: bool = True,
        gym_reset_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        assert not self.env.is_async, \
            'Please use AsyncCollector for async envs.'

        if n_step is not None:
            assert n_episode is None, \
                f'Only one of n_step or n_episode is allowed, got both.'
            assert n_step > 0
            if n_step % self.env_num != 0:
                warnings.warn(
                    f'n_step={n_step} is not a multiple of #env ({self.env_num}), '
                    f'which may cause extra transitions in the buffer.'
                )
            ready_env_ids = np.arange(self.env_num)
        elif n_episode is not None:
            assert n_episode > 0
            ready_env_ids = np.arange(min(self.env_num, n_episode))
            self.data     = self.data[:min(self.env_num, n_episode)]
        else:
            raise TypeError('Specify at least one of n_step or n_episode.')

        start_time    = time.time()
        step_count    = 0
        episode_count = 0

        ep_rews, ep_lens, ep_idxs = [], [], []
        ep_ratios, ep_nums        = [], []
        ep_weight_ratios          = []
        ep_cog_offsets            = []
        ep_height_stds            = []
        ep_net_stables            = []

        while True:
            assert len(self.data) == len(ready_env_ids)
            last_state = self.data.policy.pop('hidden_state', None)

            if random:
                try:
                    acts = [self._action_space[i].sample() for i in ready_env_ids]
                except TypeError:
                    acts = [self._action_space.sample() for _ in ready_env_ids]
                self.data.update(act=self.policy.map_action_inverse(acts))
            else:
                if no_grad:
                    with torch.no_grad():
                        result = self.policy(self.data, last_state)
                else:                    
                    result = self.policy(self.data, last_state)
                policy = result.get('policy', Batch())
                state  = result.get('state', None)
                if state is not None:
                    policy.hidden_state = state
                act = to_numpy(result.act)
                if self.exploration_noise:
                    act = self.policy.exploration_noise(act, self.data)
                self.data.update(policy=policy, act=act)

            obs_next, rew, terminated, truncated, info = \
                self.env.step(self.policy.map_action(self.data.act), ready_env_ids)
            done = np.logical_or(terminated, truncated)
            self.data.update(
                obs_next=obs_next, rew=rew,
                terminated=terminated, truncated=truncated,
                done=done, info=info
            )

            if self.preprocess_fn:
                self.data.update(self.preprocess_fn(
                    obs_next=self.data.obs_next, rew=self.data.rew,
                    done=self.data.done,         info=self.data.info,
                    policy=self.data.policy,     env_id=ready_env_ids,
                    act=self.data.act,
                ))

            if render:
                self.env.render()
                if render > 0:
                    time.sleep(render)

            ptr, ep_rew, ep_len, ep_idx = self.buffer.add(
                self.data, buffer_ids=ready_env_ids
            )
            step_count += len(ready_env_ids)

            if np.any(done):
                local  = np.where(done)[0]
                global_ = ready_env_ids[local]
                episode_count += len(local)

                ep_lens.append(ep_len[local])
                ep_rews.append(ep_rew[local])
                ep_idxs.append(ep_idx[local])
                ep_ratios.append(self.data.info['ratio'][local])
                ep_nums.append(self.data.info['counter'][local])
                ep_weight_ratios.append(self.data.info['weight_ratio'][local])
                ep_cog_offsets.append(self.data.info['cog_offset'][local])
                ep_height_stds.append(self.data.info['height_std'][local])
                ep_net_stables.append(self.data.info['net_stable'][local])

                self._reset_env_with_ids(local, global_, gym_reset_kwargs)
                for i in local:
                    self._reset_state(i)

                if n_episode:
                    surplus = len(ready_env_ids) - (n_episode - episode_count)
                    if surplus > 0:
                        mask = np.ones_like(ready_env_ids, dtype=bool)
                        mask[local[:surplus]] = False
                        ready_env_ids = ready_env_ids[mask]
                        self.data     = self.data[mask]

            self.data.obs = self.data.obs_next

            if (n_step    and step_count    >= n_step or
                    n_episode and episode_count >= n_episode):
                break

        self.collect_step    += step_count
        self.collect_episode += episode_count
        self.collect_time    += max(time.time() - start_time, 1e-9)

        if n_episode:
            self.data = Batch(
                obs={}, act={}, rew={}, terminated={}, truncated={},
                done={}, obs_next={}, info={}, policy={}
            )
            self.reset_env()

        if episode_count > 0:
            rews   = np.concatenate(ep_rews)
            lens   = np.concatenate(ep_lens)
            idxs   = np.concatenate(ep_idxs)
            ratios = np.concatenate(ep_ratios)
            nums   = np.concatenate(ep_nums)
            weight_ratio = float(np.concatenate(ep_weight_ratios).mean())
            cog_offset   = float(np.concatenate(ep_cog_offsets).mean())
            height_std   = float(np.concatenate(ep_height_stds).mean())
            net_stable   = float(np.concatenate(ep_net_stables).mean())
        else:
            rews = lens = idxs = ratios = nums = np.array([])
            weight_ratio = cog_offset = height_std = net_stable = 0.0

        return {
            'n/ep':         episode_count,
            'n/st':         step_count,
            'rews':         rews,
            'lens':         lens,
            'idxs':         idxs,
            'rew':          rews.mean()   if len(rews)   else 0,
            'len':          lens.mean()   if len(lens)   else 0,
            'rew_std':      rews.std()    if len(rews)   else 0,
            'len_std':      lens.std()    if len(lens)   else 0,
            'ratios':       ratios,
            'ratio':        ratios.mean() if len(ratios) else 0,
            'ratio_std':    ratios.std()  if len(ratios) else 0,
            'nums':         nums,
            'num':          nums.mean()   if len(nums)   else 0,
            'num_std':      nums.std()    if len(nums)   else 0,
            'weight_ratio': weight_ratio,
            'cog_offset':   cog_offset,
            'height_std':   height_std,
            'net_stable':   net_stable,
        }