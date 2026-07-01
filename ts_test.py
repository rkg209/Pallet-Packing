import os
import sys

curr_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(curr_path))

import torch
from tianshou.utils.net.common import ActorCritic

import arguments
from masked_ppo import MaskedPPOPolicy
from mycollector import PackCollector
from tools import CategoricalMasked, registration_envs, set_seed
from ts_train import build_net, make_envs


def test(args):
    """Load a checkpoint and evaluate it over args.test_episode episodes."""
    device = torch.device('cuda', args.device) \
        if args.cuda and torch.cuda.is_available() else torch.device('cpu')

    set_seed(args.seed, args.cuda, args.cuda_deterministic)

    _, test_envs = make_envs(args, test_shuffle=True)

    actor, critic = build_net(args, device)
    optim = torch.optim.Adam(
        ActorCritic(actor, critic).parameters(),
        lr=args.opt.lr, eps=args.opt.eps
    )
    policy = MaskedPPOPolicy(
        actor=actor,
        critic=critic,
        optim=optim,
        dist_fn=CategoricalMasked,
        discount_factor=args.train.gamma,
        eps_clip=args.train.clip_param,
        advantage_normalization=False,
        vf_coef=args.loss.value,
        ent_coef=args.loss.entropy,
        gae_lambda=args.train.gae_lambda,
    )

    assert args.ckp is not None, 'Provide a checkpoint path with --ckp'
    policy.load_state_dict(torch.load(args.ckp, map_location=device))
    policy.eval()

    collector = PackCollector(policy, test_envs)
    result    = collector.collect(n_episode=args.test_episode)

    for i in range(args.test_episode):
        print(f'episode {i+1:>4}  ratio: {result["ratios"][i]:.4f}  '
              f'items: {result["nums"][i]:.0f}')

    print('---------------------------------------------------')
    print(f'mean ratio : {result["ratio"]:.4f} ± {result["ratio_std"]:.4f}')
    print(f'mean items : {result["num"]:.2f}')
    print(f'weight_ratio : {result["weight_ratio"]:.4f}')
    print(f'cog_offset   : {result["cog_offset"]:.4f}')
    print(f'net_stable   : {result["net_stable"]:.4f}')


if __name__ == '__main__':
    registration_envs()
    args = arguments.get_args()
    args.train.algo           = args.train.algo.upper()
    args.train.step_per_collect = args.train.num_processes * args.train.num_steps
    if args.render:
        args.test_episode = 1
    test(args)
