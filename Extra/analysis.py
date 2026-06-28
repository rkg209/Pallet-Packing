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
CONTAINER  = [10, 15, 20]
# ──────────────────────────────────────────────────────────────────

registration_envs()

box_small = max(1, int(max(CONTAINER) / 10))
box_big   = max(2, int(max(CONTAINER) / 2))
ITEM_SET  = []
for i in range(box_small, box_big + 1):
    for j in range(box_small, box_big + 1):
        for k in range(box_small, box_big + 1):
            ITEM_SET.append((i, j, k))

env = gym.make(
    'OnlinePack-v1',
    container_size=CONTAINER,
    enable_rotation=True,
    data_type='random',
    item_set=ITEM_SET,
    reward_type=None,
    action_scheme='EMS',
    k_placement=80,
    is_render=False
)

device = torch.device('cpu')
args   = get_args()
args.env.container_size = CONTAINER

actor_net, critic_net = build_net(args, device)
actor_critic = ActorCritic(actor_net, critic_net)
optim = torch.optim.Adam(
    actor_critic.parameters(),
    lr=args.opt.lr, eps=args.opt.eps
)

policy = MaskedPPOPolicy(
    actor=actor_net,
    critic=critic_net,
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
policy.eval()

obs, info = env.reset()
raw_env = env.unwrapped

total_reward = 0
step = 0
done = False

print('Container:', CONTAINER)
print('=' * 70)

while not done:
    mask  = obs['mask']
    valid = np.where(mask)[0]

    if len(valid) == 0:
        # ── Diagnose WHY no valid actions ────────────────────────
        print()
        print('EPISODE ENDED — No valid actions')
        print('=' * 70)

        container  = raw_env.container
        next_box   = raw_env.next_box
        heightmap  = container.heightmap
        bin_vol    = CONTAINER[0] * CONTAINER[1] * CONTAINER[2]
        filled_vol = sum(
            b.size_x * b.size_y * b.size_z
            for b in container.boxes
        )
        empty_vol  = bin_vol - filled_vol

        print()
        print('SPACE ANALYSIS:')
        print('  Bin volume     :', bin_vol)
        print('  Filled volume  :', filled_vol)
        print('  Empty volume   :', empty_vol,
              '(%.1f%%)' % (100 * empty_vol / bin_vol))
        print('  Items packed   :', len(container.boxes))
        print('  Final ratio    :', round(container.get_volume_ratio(), 4))

        print()
        print('HEIGHTMAP (top view, each cell = stack height):')
        hm = heightmap
        print('  Max height:', hm.max(),
              '/ Bin height:', CONTAINER[2])
        print('  Cells at max height:',
              np.sum(hm == hm.max()))
        print('  Cells completely empty:',
              np.sum(hm == 0))
        print()

        # Print heightmap as grid
        print('  Heightmap grid:')
        for y in range(CONTAINER[1]-1, -1, -1):
            row = '  '
            for x in range(CONTAINER[0]):
                row += '%3d' % hm[x, y]
            print(row)

        print()
        print('NEXT ITEM that failed to place:')
        print('  Item size:', next_box)

        # Check WHY each EMS failed
        from envs.Packing.ems import compute_ems
        all_ems = compute_ems(heightmap,
                              container_h=CONTAINER[2])
        all_ems.sort(key=lambda x: [x[2], x[1], x[0]])

        print()
        print('EMS ANALYSIS (top 10 candidates):')
        print('  Total EMSs found:', len(all_ems))

        fail_boundary  = 0
        fail_height    = 0
        fail_stability = 0
        fail_size      = 0

        for ems in all_ems:
            for orient in range(2):
                if orient == 0:
                    bx, by, bz = next_box
                else:
                    bx, by, bz = next_box[1], next_box[0], next_box[2]

                # Check 1: EMS size
                if (ems[3]-ems[0] < bx or
                    ems[4]-ems[1] < by or
                    ems[5]-ems[2] < bz):
                    fail_size += 1
                    continue

                # Check 2: Boundary
                if (ems[0]+bx > CONTAINER[0] or
                    ems[1]+by > CONTAINER[1]):
                    fail_boundary += 1
                    continue

                # Check 3: Height
                pos_z = int(heightmap[
                    ems[0]:ems[0]+bx,
                    ems[1]:ems[1]+by
                ].max())
                if pos_z + bz > CONTAINER[2]:
                    fail_height += 1
                    continue

                # Check 4: Stability
                if not container.is_stable(
                    [bx, by, bz],
                    [ems[0], ems[1], pos_z]
                ):
                    fail_stability += 1

        print('  Failure reasons for next item %s:' % str(next_box))
        print('    EMS too small    :', fail_size)
        print('    Out of boundary  :', fail_boundary)
        print('    Exceeds height   :', fail_height)
        print('    Stability failed :', fail_stability)

        # Support analysis for placed items
        print()
        print('STABILITY ANALYSIS of placed items:')
        unstable_count = 0
        for i, box in enumerate(container.boxes):
            if box.pos_z == 0:
                support_pct = 100.0
            else:
                # count support points
                x1 = box.pos_x
                x2 = box.pos_x + box.size_x
                y1 = box.pos_y
                y2 = box.pos_y + box.size_y
                z  = box.pos_z
                support = 0
                total   = box.size_x * box.size_y
                for x in range(x1, x2):
                    for y in range(y1, y2):
                        if heightmap[x, y] >= z:
                            support += 1
                support_pct = 100.0 * support / total

            if support_pct < 50:
                unstable_count += 1
                print('  Item %2d: size=%s pos=(%d,%d,%d) '
                      'support=%.1f%% ← UNSTABLE' % (
                    i+1,
                    str((box.size_x, box.size_y, box.size_z)),
                    box.pos_x, box.pos_y, box.pos_z,
                    support_pct
                ))

        if unstable_count == 0:
            print('  All items have >50%% support — stable')
        print('  Items with <100%% support (some overhang):')

        overhang_count = 0
        for i, box in enumerate(container.boxes):
            if box.pos_z == 0:
                continue
            x1, x2 = box.pos_x, box.pos_x + box.size_x
            y1, y2 = box.pos_y, box.pos_y + box.size_y
            z = box.pos_z
            support = sum(
                1 for x in range(x1, x2)
                  for y in range(y1, y2)
                  if heightmap[x, y] >= z
            )
            total   = box.size_x * box.size_y
            pct     = 100.0 * support / total
            if pct < 100:
                overhang_count += 1
                print('  Item %2d: size=%s support=%.1f%%' % (
                    i+1,
                    str((box.size_x, box.size_y, box.size_z)),
                    pct
                ))
        if overhang_count == 0:
            print('  All items fully supported')
        break

    obs_t  = torch.as_tensor(
        obs['obs'], dtype=torch.float32
    ).unsqueeze(0)
    mask_t = torch.as_tensor(
        mask, dtype=torch.float32
    ).unsqueeze(0)

    batch_obs = Batch(obs=obs_t, mask=mask_t)
    batch     = Batch(obs=batch_obs)

    with torch.no_grad():
        result = policy(batch)

    action = result.act.item()
    obs, reward, terminated, truncated, info = env.step(action)
    done          = terminated or truncated
    total_reward += reward
    step         += 1

    print('Step %3d | reward: %.4f | ratio: %.4f | items: %d' % (
        step, reward, info['ratio'], info['counter']
    ))