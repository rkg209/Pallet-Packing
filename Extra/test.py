import warnings
warnings.filterwarnings('ignore')
import torch
import numpy as np
from tools import registration_envs, CategoricalMasked
from arguments import get_args
from ts_train import build_net
from masked_ppo import MaskedPPOPolicy
from tianshou.utils.net.common import ActorCritic
from tianshou.data import Batch
import gymnasium as gym

# ── Config ────────────────────────────────────────────────────────
CHECKPOINT = 'logs/OnlinePack-v1_10-10-10_EMS_80_random_PPO_seed5_Adam_2026.03.24-22-49-20/policy_step_final.pth'
CONTAINER  = [10, 10, 10]
ITEM_SET   = [(i,j,k) for i in range(1,6)
                       for j in range(1,6)
                       for k in range(1,6)]

# ── Mode: 'random' or 'custom' ────────────────────────────────────
MODE = 'custom'   # change to 'custom' to use your own sequence

# Custom sequence — edit freely, items must be within [1,5] per dim
CUSTOM_ITEMS = [
    (5, 5, 5),
    (3, 3, 3),
    (2, 4, 2),
    (1, 1, 5),
    (4, 2, 3),
    (2, 2, 2),
    (3, 1, 4),
    (1, 3, 3),
    (4, 4, 1),
    (2, 3, 5),
]
# ──────────────────────────────────────────────────────────────────

registration_envs()

# For custom mode, override the box creator after env creation
env = gym.make(
    'OnlinePack-v1',
    container_size=CONTAINER,
    enable_rotation=True,
    data_type='random',
    item_set=ITEM_SET,
    reward_type=None,
    action_scheme='EMS',
    k_placement=80
)

# Inject custom sequence if needed
if MODE == 'custom':
    from envs.Packing.binCreator import RandomBoxCreator
    class FixedBoxCreator(RandomBoxCreator):
        def __init__(self, items):
            super().__init__(items)
            self.fixed_items = list(items)
            self.idx = 0
        def reset(self):
            self.box_list.clear()
            self.idx = 0
        def generate_box_size(self, **kwargs):
            if self.idx < len(self.fixed_items):
                self.box_list.append(self.fixed_items[self.idx])
                self.idx += 1
            else:
                # pad with large item to end episode
                self.box_list.append((10, 10, 10))
    env.unwrapped.box_creator = FixedBoxCreator(CUSTOM_ITEMS)
    print('Using CUSTOM item sequence:')
    for i, item in enumerate(CUSTOM_ITEMS):
        print('  Item', i+1, ':', item)
else:
    print('Using RANDOM item sequence')

print('Container:', CONTAINER)
print()

# ── Build Network ─────────────────────────────────────────────────
device = torch.device('cpu')
args = get_args()
actor, critic = build_net(args, device)
actor_critic  = ActorCritic(actor, critic)
optim = torch.optim.Adam(
    actor_critic.parameters(),
    lr=args.opt.lr,
    eps=args.opt.eps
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

policy.load_state_dict(torch.load(CHECKPOINT, map_location=device))
print('Loaded checkpoint:', CHECKPOINT)
policy.eval()

# ── Run Episode ───────────────────────────────────────────────────
obs, info = env.reset()
print()
print('Episode started')
print('-' * 50)

total_reward = 0
step = 0
done = False

while not done:
    mask = obs['mask']
    valid = np.where(mask)[0]

    if len(valid) == 0:
        print('No valid actions — bin is full')
        break

    obs_t  = torch.as_tensor(obs['obs'],  dtype=torch.float32).unsqueeze(0)
    mask_t = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)

    batch_obs = Batch(obs=obs_t, mask=mask_t)
    batch     = Batch(obs=batch_obs)

    with torch.no_grad():
        result = policy(batch)

    action = result.act.item()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    total_reward += reward
    step += 1

    ems_idx = action % 80
    orient  = action // 80
    print('Step', str(step).rjust(3),
          '| action:', str(action).rjust(3),
          '| EMS:', str(ems_idx).rjust(2),
          '| orient:', orient,
          '| reward:', str(round(reward, 4)).ljust(6),
          '| ratio:', str(round(info['ratio'], 4)).ljust(6),
          '| items:', info['counter'])

print('-' * 50)
print('Final ratio  :', round(info['ratio'], 4))
print('Items packed :', info['counter'])
print('Total reward :', round(total_reward, 4))