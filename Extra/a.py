
import sys
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

def run_tests_1_to_3():
    print('=' * 60)
    print('Step 10 — Full Integration Test')
    print('=' * 60)

    # ── Test 1: Config ────────────────────────────────────────────
    print()
    print('Test 1 — Config loads correctly:')
    import arguments
    import importlib
    importlib.reload(arguments)
    sys.argv = ['test', '--config', 'cfg/pallet_config.yaml',
                '--no-cuda']
    args = arguments.get_args()
    print('  env id:', args.env.id)
    print('  pallet_size:', list(args.env.pallet_size))
    print('  max_H:', args.env.max_H)
    print('  item set size:', len(args.env.box_size_set))
    assert args.env.id == 'PalletPack-v1'
    print('  Config: OK')

    # ── Test 2: Build system ──────────────────────────────────────
    print()
    print('Test 2 — Build full system:')
    import torch
    from tools import CategoricalMasked
    from ts_train import build_net
    from masked_ppo import MaskedPPOPolicy
    from tianshou.utils.net.common import ActorCritic

    args.train.step_per_collect = (
        args.train.num_processes * args.train.num_steps
    )
    args.train.algo = args.train.algo.upper()

    device       = torch.device('cpu')
    actor, critic = build_net(args, device)
    actor_critic  = ActorCritic(actor, critic)
    optim = torch.optim.Adam(
        actor_critic.parameters(),
        lr=args.opt.lr, eps=args.opt.eps
    )
    policy = MaskedPPOPolicy(
        actor=actor, critic=critic, optim=optim,
        dist_fn=CategoricalMasked,
        discount_factor=args.train.gamma,
        eps_clip=args.train.clip_param,
        advantage_normalization=False,
        vf_coef=args.loss.value,
        ent_coef=args.loss.entropy,
        gae_lambda=args.train.gae_lambda,
    )
    print('  Policy built: OK')

    # ── Test 3: Single env step ───────────────────────────────────
    print()
    print('Test 3 — Single env step through policy:')
    import numpy as np
    import gymnasium as gym
    from tools import registration_envs
    from tianshou.data import Batch

    registration_envs()
    env = gym.make(
        'PalletPack-v1',
        pallet_size=list(args.env.pallet_size),
        max_H=int(args.env.max_H),
        pallet_tare=float(args.env.pallet_tare),
        max_gross_weight=float(args.env.max_gross_weight),
        net_margin=args.env.net_margin,
        net_margin_type=args.env.net_margin_type,
        item_set=args.env.box_size_set,
        enable_rotation=args.env.rot,
        reward_lambdas=args.reward,
        action_scheme=args.env.scheme,
        k_placement=args.env.k_placement,
        density_min=float(args.env.density_min),
        density_max=float(args.env.density_max),
        proportional_fraction=float(
            args.env.proportional_fraction),
        weight_min=float(args.env.weight_min),
        weight_max=float(args.env.weight_max),
    )
    obs, _ = env.reset()
    obs_t  = torch.as_tensor(
        obs['obs'], dtype=torch.float32
    ).unsqueeze(0)
    mask_t = torch.as_tensor(
        obs['mask'], dtype=torch.float32
    ).unsqueeze(0)
    batch_in = Batch(obs=Batch(obs=obs_t, mask=mask_t))
    with torch.no_grad():
        result = policy(batch_in)
    action = result.act.item()
    obs2, reward, term, trunc, info = env.step(action)
    print('  action:', action)
    print('  reward:', round(reward, 4))
    print('  info:', {
        k: round(float(v), 4) for k, v in info.items()
    })
    assert info['counter'] == 1
    print('  Single env step: OK')

    return args, policy, optim


def run_tests_4_to_5(args, policy, optim):
    import torch
    import numpy as np
    from tianshou.data import VectorReplayBuffer
    from tianshou.trainer import onpolicy_trainer
    from tianshou.utils import LazyLogger
    from mycollector import PackCollector
    from ts_train import make_envs

    # ── Test 4: Full training run ─────────────────────────────────
    print()
    print('Test 4 — Full training run (3 epochs):')
    print('  (This may take 1-2 minutes...)')

    train_envs, test_envs = make_envs(args)

    buffer = VectorReplayBuffer(
        total_size=10000,
        buffer_num=len(train_envs)
    )
    train_collector = PackCollector(policy, train_envs, buffer)
    test_collector  = PackCollector(policy, test_envs)

    result = onpolicy_trainer(
        policy,
        train_collector,
        test_collector,
        max_epoch=3,
        step_per_epoch=args.train.step_per_epoch,
        repeat_per_collect=args.train.repeat_per_collect,
        episode_per_test=5,
        batch_size=args.train.batch_size,
        step_per_collect=args.train.step_per_collect,
        train_fn=lambda epoch, step: None,
        save_best_fn=lambda policy: None,
        save_checkpoint_fn=lambda e, s, g: None,
        logger=LazyLogger(),
        test_in_train=False
    )

    print()
    print('  Training result:')
    for k, v in result.items():
        if isinstance(v, float):
            print('    %s: %.4f' % (k, v))
        else:
            print('    %s: %s' % (k, v))
    assert result['train_step'] > 0
    print('  3-epoch training: OK')

    # ── Test 5: Collector pallet metrics ──────────────────────────
    print()
    print('Test 5 — Collector returns pallet metrics:')
    test_collector.reset()
    eval_result = test_collector.collect(n_episode=10)
    print('  n/ep:', eval_result['n/ep'])
    print('  ratio:', round(eval_result['ratio'], 4))
    print('  weight_ratio:', round(eval_result['weight_ratio'], 4))
    print('  cog_offset:', round(eval_result['cog_offset'], 4))
    print('  height_std:', round(eval_result['height_std'], 4))
    print('  net_stable:', round(eval_result['net_stable'], 4))
    assert eval_result['weight_ratio'] >= 0
    assert eval_result['cog_offset']   >= 0
    assert eval_result['height_std']   >= 0
    print('  Pallet metrics in collector: OK')

    train_envs.close()
    test_envs.close()

    print()
    print('=' * 60)
    print('All integration tests passed!')
    print('Pallet packing system is fully operational.')
    print('=' * 60)


if __name__ == '__main__':
    args, policy, optim = run_tests_1_to_3()
    run_tests_4_to_5(args, policy, optim)
