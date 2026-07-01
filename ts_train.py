import os
import pprint
import shutil
import sys
import time
import warnings

import numpy as np
import tianshou as ts
import torch
from tianshou.data import VectorReplayBuffer
from tianshou.trainer import onpolicy_trainer
from tianshou.utils import LazyLogger, TensorboardLogger
from tianshou.utils.net.common import ActorCritic
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter

import arguments
import model
from masked_a2c import MaskedA2CPolicy
from masked_ppo import MaskedPPOPolicy
from mycollector import PackCollector
from tools import CategoricalMasked, registration_envs, set_seed

warnings.filterwarnings('ignore')


def make_envs(args, test_shuffle=True):
    """Build (train_envs, test_envs) SubprocVectorEnvs from a loaded config."""
    import gymnasium as gym

    k_max                = int(args.env.get('k_max', 1))
    enforce_heavy_bottom = bool(args.env.get('enforce_heavy_bottom', False))
    box_type             = args.env.get('box_type', 'random')
    fixed_items          = args.env.get('fixed_items', None)

    def _make_env(shuffle):
        registration_envs()
        return gym.make(
            args.env.id,
            pallet_size=list(args.env.pallet_size),
            max_H=int(args.env.max_H),
            pallet_tare=float(args.env.pallet_tare),
            max_gross_weight=float(args.env.max_gross_weight),
            net_margin=args.env.net_margin,
            net_margin_type=args.env.net_margin_type,
            item_set=args.env.box_size_set,
            enable_rotation=args.env.rot,
            reward_lambdas=args.reward,
            k_placement=args.env.k_placement,
            k_max=k_max,
            box_type=box_type,
            fixed_items=fixed_items,
            shuffle=shuffle,
            enforce_heavy_bottom=enforce_heavy_bottom,
            density_min=float(args.env.density_min),
            density_max=float(args.env.density_max),
            proportional_fraction=float(args.env.proportional_fraction),
            weight_min=float(args.env.weight_min),
            weight_max=float(args.env.weight_max),
        )

    make_train_env = lambda: _make_env(shuffle=args.env.shuffle)
    make_test_env  = lambda: _make_env(shuffle=test_shuffle)  # never shuffle during evaluation

    train_envs = ts.env.SubprocVectorEnv(
        [make_train_env for _ in range(args.train.num_processes)]
    )
    test_envs = ts.env.SubprocVectorEnv([make_test_env])
    train_envs.seed(args.seed)
    test_envs.seed(args.seed)
    return train_envs, test_envs


def build_net(args, device):
    """Build the shared ShareNet backbone plus ActorHead/CriticHead on device."""
    k_max          = int(args.env.get('k_max', 1))
    container_size = list(args.env.pallet_size) + [int(args.env.max_H)]

    feature_net = model.ShareNet(
        k_placement=args.env.k_placement,
        box_max_size=args.env.box_big,
        container_size=container_size,
        embed_size=args.model.embed_dim,
        num_layers=args.model.num_layers,
        forward_expansion=args.model.forward_expansion,
        heads=args.model.heads,
        dropout=args.model.dropout,
        device=device,
        k_max=k_max,
    )
    actor = model.ActorHead(
        preprocess_net=feature_net,
        embed_size=args.model.embed_dim,
        padding_mask=args.model.padding_mask,
        device=device,
    ).to(device)
    critic = model.CriticHead(
        preprocess_net=feature_net,
        k_placement=args.env.k_placement,
        embed_size=args.model.embed_dim,
        padding_mask=args.model.padding_mask,
        device=device,
    ).to(device)
    return actor, critic


def train(args):
    """Run PPO/A2C training per args, logging to logs/<run_name>/ and saving checkpoints."""
    device = torch.device('cuda', args.device) \
        if args.cuda and torch.cuda.is_available() else torch.device('cpu')

    set_seed(args.seed, args.cuda, args.cuda_deterministic)

    k_max    = int(args.env.get('k_max', 1))
    date     = time.strftime(r'%Y.%m.%d-%H-%M-%S', time.localtime())
    size_str = f'{args.env.pallet_size[0]}-{args.env.pallet_size[1]}-{args.env.max_H}'
    run_name = (
        f'{args.env.id}_{size_str}_EMS_{args.env.k_placement}'
        f'_k{k_max}_{args.env.box_type}_{args.train.algo}'
        f'_seed{args.seed}_{args.opt.optimizer}_{date}'
    )
    log_path = os.path.join('logs', run_name)
    is_debug = sys.gettrace() is not None

    train_envs, test_envs = make_envs(args)
    actor, critic         = build_net(args, device)
    actor_critic          = ActorCritic(actor, critic)

    if args.opt.optimizer == 'Adam':
        optim = torch.optim.Adam(
            actor_critic.parameters(), lr=args.opt.lr, eps=args.opt.eps
        )
    elif args.opt.optimizer == 'RMSprop':
        optim = torch.optim.RMSprop(
            actor_critic.parameters(),
            lr=args.opt.lr, eps=args.opt.eps, alpha=args.opt.alpha,
        )
    else:
        raise NotImplementedError(f'Unknown optimizer: {args.opt.optimizer}')

    lr_scheduler = None
    if args.opt.lr_decay:
        total_updates = (
            np.ceil(args.train.step_per_epoch / args.train.step_per_collect)
            * args.train.epoch
        )
        lr_scheduler = LambdaLR(
            optim, lr_lambda=lambda epoch: 1 - epoch / total_updates
        )

    if args.train.algo == 'PPO':
        policy = MaskedPPOPolicy(
            actor=actor, critic=critic, optim=optim,
            dist_fn=CategoricalMasked,
            discount_factor=args.train.gamma,
            eps_clip=args.train.clip_param,
            advantage_normalization=False,
            vf_coef=args.loss.value,
            ent_coef=args.loss.entropy,
            gae_lambda=args.train.gae_lambda,
            lr_scheduler=lr_scheduler,
        )
    elif args.train.algo == 'A2C':
        policy = MaskedA2CPolicy(
            actor, critic, optim, CategoricalMasked,
            discount_factor=args.train.gamma,
            vf_coef=args.loss.value,
            ent_coef=args.loss.entropy,
            gae_lambda=args.train.gae_lambda,
            lr_scheduler=lr_scheduler,
        )
    else:
        raise NotImplementedError(f'Unknown algorithm: {args.train.algo}')

    if not is_debug:
        writer = SummaryWriter(log_path)
        logger = TensorboardLogger(
            writer=writer,
            train_interval=args.log_interval,
            update_interval=args.log_interval,
        )
        shutil.copy(args.config, log_path)
        shutil.copy('model.py', log_path)
        shutil.copy('arguments.py', log_path)
    else:
        logger = LazyLogger()

    def save_best_fn(policy):
        if not is_debug:
            torch.save(policy.state_dict(),
                       os.path.join(log_path, 'policy_step_best.pth'))

    def save_checkpoint_fn(epoch, env_step, gradient_step):
        if not is_debug:
            path = os.path.join(log_path, 'checkpoint.pth')
            torch.save({'model': policy.state_dict(),
                        'optim': optim.state_dict()}, path)
            return path

    buffer          = VectorReplayBuffer(total_size=10000, buffer_num=len(train_envs))
    train_collector = PackCollector(policy, train_envs, buffer)
    test_collector  = PackCollector(policy, test_envs)

    result = onpolicy_trainer(
        policy,
        train_collector,
        test_collector,
        max_epoch=args.train.epoch,
        step_per_epoch=args.train.step_per_epoch,
        repeat_per_collect=args.train.repeat_per_collect,
        episode_per_test=10,
        batch_size=args.train.batch_size,
        step_per_collect=args.train.step_per_collect,
        train_fn=lambda epoch, step: None,
        save_best_fn=save_best_fn,
        save_checkpoint_fn=save_checkpoint_fn,
        logger=logger,
        test_in_train=False,
    )

    torch.save(policy.state_dict(),
               os.path.join(log_path, 'policy_step_final.pth'))
    pprint.pprint(f'Finished training!\n{result}')

    # ── Final evaluation ──────────────────────────────────────────
    print('Testing agent ...')
    policy.eval()
    test_envs.seed(args.seed)
    test_collector.reset()
    res = test_collector.collect(n_episode=1000)
    print(
        f"Result over {res['n/ep']} episodes: "
        f"ratio={res['ratio']:.4f} ± {res['ratio_std']:.4f}  "
        f"items={res['num']:.2f}"
    )
    print(
        f"  weight_ratio={res['weight_ratio']:.4f}  "
        f"cog_offset={res['cog_offset']:.4f}  "
        f"height_std={res['height_std']:.4f}  "
        f"net_stable={res['net_stable']:.4f}"
    )
    if not is_debug:
        fname = f"{res['ratio']:.4f}_{res['ratio_std']:.4f}_{res['num']:.1f}.txt"
        with open(os.path.join(log_path, fname), 'w') as f:
            f.write(str(result).replace('{', '').replace('}', '').replace(', ', '\n'))


if __name__ == '__main__':
    registration_envs()
    args = arguments.get_args()
    args.train.algo             = args.train.algo.upper()
    args.train.step_per_collect = args.train.num_processes * args.train.num_steps
    train(args)
