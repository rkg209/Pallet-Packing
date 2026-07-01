import argparse
import os

from omegaconf import DictConfig, OmegaConf

curr_path = os.path.dirname(os.path.abspath(__file__))


def get_args() -> DictConfig:
    """Parse CLI args, load the YAML config, and expand box_size_set from it."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='cfg/config.yaml')
    parser.add_argument('--ckp', type=str, default=None,
                        help='Path to checkpoint for testing')
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--test-episode', type=int, default=1000)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()

    args.config = os.path.join(curr_path, args.config)
    cfg = OmegaConf.load(args.config)

    pallet_size = list(cfg.env.pallet_size)
    max_H       = int(cfg.env.max_H)

    foot_min = max(1, int(min(pallet_size) * float(cfg.env.get('foot_min_frac', 0.05))))
    foot_max = max(2, int(min(pallet_size) * float(cfg.env.get('foot_max_frac', 0.30))))
    h_min    = max(1, int(max_H           * float(cfg.env.get('h_min_frac',    0.05))))
    h_max    = max(2, int(max_H           * float(cfg.env.get('h_max_frac',    0.30))))
    step     = int(cfg.env.get('step', 1))

    box_size_set = [
        (l, w, h)
        for l in range(foot_min, foot_max + 1, step)
        for w in range(foot_min, foot_max + 1, step)
        for h in range(h_min,    h_max    + 1, step)
    ]

    cfg.env.box_small    = foot_min
    cfg.env.box_big      = foot_max
    cfg.env.box_size_set = box_size_set

    k_max = int(cfg.env.get('k_max', 1))
    cfg.env.k_max = k_max

    if cfg.env.get('fixed_items') is not None:
        cfg.env.box_size_set = [tuple(x) for x in cfg.env.fixed_items]
        print(f'Fixed item set: {cfg.env.box_size_set}')
    else:
        print(f'Pallet item set: {cfg.env.box_size_set}')
        print(f'  footprint range: {foot_min} to {foot_max}')
        print(f'  height range:    {h_min} to {h_max}')
        print(f'  item set size:   {len(box_size_set)}')

    print(f'  k_max (lookahead): {k_max}')

    cfg.cuda = not args.no_cuda
    cfg = OmegaConf.merge(cfg, vars(args))
    return cfg
