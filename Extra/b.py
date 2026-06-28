import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
import numpy as np
import arguments, importlib
importlib.reload(arguments)
sys.argv = ['test','--config','cfg/pallet_config.yaml','--no-cuda']
args = arguments.get_args()

import gymnasium as gym
from tools import registration_envs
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
    proportional_fraction=float(args.env.proportional_fraction),
    weight_min=float(args.env.weight_min),
    weight_max=float(args.env.weight_max),
)

# Run 5 episodes, track reward statistics
all_rewards = []
all_ratios  = []
for ep in range(5):
    obs, _ = env.reset()
    ep_reward = 0
    done = False
    steps = 0
    while not done:
        mask  = obs['mask']
        valid = np.where(mask)[0]
        if len(valid) == 0:
            break
        action = int(valid[0])
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        ep_reward += reward
        steps += 1
    all_rewards.append(ep_reward)
    all_ratios.append(info['ratio'])
    print('Episode %d: steps=%d reward=%.4f ratio=%.4f '
          'weight_ratio=%.4f cog_offset=%.4f' % (
        ep+1, steps, ep_reward,
        info['ratio'], info['weight_ratio'], info['cog_offset']
    ))

print()
print('Mean reward:', round(np.mean(all_rewards), 4))
print('Mean ratio:', round(np.mean(all_ratios), 4))
print('Rewards all positive:', all(r > 0 for r in all_rewards))
