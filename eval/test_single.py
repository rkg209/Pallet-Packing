"""
test_single.py
==================
Run a single pallet packing episode with a trained policy.
Records every step in detail and saves PNGs + GIF of the sequence.

Input items are read from INPUT_FILE (one item per line: l w h weight).
"""

import importlib
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

import gymnasium as gym
import numpy as np
import torch
import vtk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import arguments as arguments_module
from masked_ppo import MaskedPPOPolicy
from tianshou.data import Batch
from tianshou.utils.net.common import ActorCritic
from tools import CategoricalMasked, registration_envs, set_seed
from ts_train import build_net


# ═══════════════════════════════════════════════════════════════════
# CONFIGURE HERE
# ═══════════════════════════════════════════════════════════════════

CONFIG_FILE = 'cfg/config.yaml'
CHECKPOINT  = 'logs/PalletPack-v1_10-10-10_EMS_80_k1_fixed_PPO_seed42_Adam_2026.05.22-16-00-28/policy_step_final.pth'
OUTPUT_DIR  = 'output'

# Path to input.txt — set None to use random items from config
INPUT_FILE  = 'data/input.txt'

# Render options
LIVE_RENDER = False    # show VTK window live (requires display)
GIF_DELAY   = 700     # milliseconds per frame in GIF

# ═══════════════════════════════════════════════════════════════════


# ── Input reader ──────────────────────────────────────────────────

def read_input_file(path):
    """
    Parse input.txt into a list of (l, w, h, weight) tuples.
    Each non-comment, non-blank line must have exactly 4 numbers.
    """
    items = []
    with open(path) as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.split('#')[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(
                    f'{path} line {lineno}: expected "l w h weight", got: {raw.rstrip()}'
                )
            items.append(tuple(float(x) for x in parts))
    if not items:
        raise ValueError(f'{path} contains no items.')
    return items


# ── VTK helpers ───────────────────────────────────────────────────

PALETTE = [
    'tomato', 'steelblue', 'gold', 'mediumseagreen', 'mediumpurple',
    'coral', 'deepskyblue', 'sandybrown', 'mediumaquamarine', 'hotpink',
    'yellowgreen', 'dodgerblue', 'darkorange', 'plum', 'lightseagreen',
    'crimson', 'cornflowerblue', 'peru', 'orchid', 'teal',
]


def build_vtk_scene(pallet_size, max_H, net_margin, live):
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.96, 0.96, 0.96)

    window = vtk.vtkRenderWindow()
    window.SetWindowName(f'Pallet {pallet_size}  max_H={max_H}')
    window.SetSize(800, 650)
    window.AddRenderer(renderer)
    if not live:
        window.SetOffScreenRendering(1)

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.Initialize()

    d = 2.8 * max(pallet_size + [max_H])
    cam = vtk.vtkCamera()
    cam.SetPosition(d, -d * 0.75, d * 0.75)
    cam.SetFocalPoint(0, 0, 0)
    cam.SetViewUp(0, 0, 1)
    renderer.SetActiveCamera(cam)

    # axes
    axes = vtk.vtkAxesActor()
    tf   = vtk.vtkTransform()
    tf.Translate(-0.5*pallet_size[0], -0.5*pallet_size[1], -0.5*max_H)
    axes.SetUserTransform(tf)
    axes.SetTotalLength(pallet_size[0], pallet_size[1], max_H)
    axes.SetNormalizedTipLength(0.04, 0.04, 0.04)
    axes.AxisLabelsOff()
    renderer.AddActor(axes)

    # container wireframe
    cs = vtk.vtkCubeSource()
    cs.SetXLength(pallet_size[0])
    cs.SetYLength(pallet_size[1])
    cs.SetZLength(max_H)
    cs.SetCenter(0, 0, 0)
    cm = vtk.vtkPolyDataMapper()
    cm.SetInputConnection(cs.GetOutputPort())
    ca = vtk.vtkActor()
    ca.SetMapper(cm)
    ca.GetProperty().SetColor(0.25, 0.25, 0.25)
    ca.GetProperty().SetRepresentationToWireframe()
    ca.GetProperty().SetLineWidth(2)
    renderer.AddActor(ca)

    # net margin indicator
    m = net_margin
    if m > 0:
        ms = vtk.vtkCubeSource()
        ms.SetXLength(pallet_size[0] - 2*m)
        ms.SetYLength(pallet_size[1] - 2*m)
        ms.SetZLength(0.15)
        ms.SetCenter(0, 0, -0.5*max_H + 0.075)
        mm = vtk.vtkPolyDataMapper()
        mm.SetInputConnection(ms.GetOutputPort())
        ma = vtk.vtkActor()
        ma.SetMapper(mm)
        ma.GetProperty().SetColor(0.2, 0.7, 0.7)
        ma.GetProperty().SetOpacity(0.35)
        renderer.AddActor(ma)

    window.Render()
    return renderer, window, interactor


def add_box_to_scene(renderer, window, colors, pallet_size, max_H,
                     item_size, item_pos, color_name):
    cx = -0.5*pallet_size[0] + 0.5*item_size[0] + item_pos[0]
    cy = -0.5*pallet_size[1] + 0.5*item_size[1] + item_pos[1]
    cz = -0.5*max_H          + 0.5*item_size[2] + item_pos[2]

    cube = vtk.vtkCubeSource()
    cube.SetXLength(item_size[0])
    cube.SetYLength(item_size[1])
    cube.SetZLength(item_size[2])
    cube.SetCenter(cx, cy, cz)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(cube.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(colors.GetColor3d('red'))
    actor.GetProperty().EdgeVisibilityOn()
    actor.GetProperty().SetEdgeColor(0.08, 0.08, 0.08)
    renderer.AddActor(actor)
    window.Render()
    time.sleep(0.3)
    actor.GetProperty().SetColor(colors.GetColor3d(color_name))
    window.Render()
    time.sleep(0.5)


def capture_screenshot(window, path):
    f = vtk.vtkWindowToImageFilter()
    f.SetInput(window)
    f.Update()
    w = vtk.vtkPNGWriter()
    w.SetFileName(path)
    w.SetInputConnection(f.GetOutputPort())
    w.Write()


# ── Main ──────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Read items ────────────────────────────────────────────────
    fixed_items = None
    if INPUT_FILE is not None:
        fixed_items = read_input_file(INPUT_FILE)
        # cast l, w, h to int — env uses them as numpy slice indices
        fixed_items = [(int(l), int(w), int(h), float(wt)) for l, w, h, wt in fixed_items]
        print(f'Input file: {INPUT_FILE}  ({len(fixed_items)} items)')
        for i, it in enumerate(fixed_items):
            print(f'  {i+1:>2}: l={it[0]:.0f}  w={it[1]:.0f}  '
                  f'h={it[2]:.0f}  weight={it[3]:.1f} kg')
        print()
    else:
        print('No input file — using random items from config.')
        print()

    # ── Load config ───────────────────────────────────────────────
    importlib.reload(arguments_module)
    sys.argv = ['inspect', '--config', CONFIG_FILE, '--no-cuda']
    args = arguments_module.get_args()
    args.train.algo             = args.train.algo.upper()
    args.train.step_per_collect = args.train.num_processes * args.train.num_steps

    registration_envs()
    set_seed(args.seed, args.cuda, args.cuda_deterministic)

    pallet_size = list(args.env.pallet_size)
    max_H       = int(args.env.max_H)
    net_margin  = int(args.env.net_margin)
    k_placement = args.env.k_placement
    k_max       = int(args.env.get('k_max', 1))

    # ── Build environment ─────────────────────────────────────────
    env = gym.make(
        args.env.id,
        pallet_size=pallet_size,
        max_H=max_H,
        pallet_tare=float(args.env.pallet_tare),
        max_gross_weight=float(args.env.max_gross_weight),
        net_margin=net_margin,
        net_margin_type=args.env.net_margin_type,
        item_set=args.env.box_size_set,
        enable_rotation=args.env.rot,
        reward_lambdas=args.reward,
        k_placement=k_placement,
        k_max=k_max,
        box_type='fixed' if fixed_items else args.env.get('box_type', 'random'),
        fixed_items=fixed_items,
        shuffle=False,  # test.py always runs in fixed order
        enforce_heavy_bottom=bool(args.env.get('enforce_heavy_bottom', False)),
        density_min=float(args.env.density_min),
        density_max=float(args.env.density_max),
        proportional_fraction=float(args.env.proportional_fraction),
        weight_min=float(args.env.weight_min),
        weight_max=float(args.env.weight_max),
    )

    # ── Build policy ──────────────────────────────────────────────
    device = torch.device('cpu')
    actor, critic = build_net(args, device)
    optim = torch.optim.Adam(
        ActorCritic(actor, critic).parameters(),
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
    assert os.path.exists(CHECKPOINT), f'Checkpoint not found: {CHECKPOINT}'
    policy.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    policy.eval()
    print(f'Checkpoint: {CHECKPOINT}')
    print()

    # ── VTK setup ─────────────────────────────────────────────────
    # vtk is imported unconditionally at module level, so it's always
    # available here — vtk_ok just names the state for the render block below.
    vtk_ok   = True
    colors   = vtk.vtkNamedColors()
    renderer, vtk_window, interactor = build_vtk_scene(
        pallet_size, max_H, net_margin, LIVE_RENDER
    )
    print('VTK renderer ready.')
    print()

    # ── Episode ───────────────────────────────────────────────────
    obs, _  = env.reset()
    raw_env = env.unwrapped

    steps        = []
    total_reward = 0.0
    done         = False
    step_num     = 0
    png_paths    = []

    print('=' * 72)
    print(f'{"Step":>4}  {"Item (l,w,h,wt)":>20}  {"Pos (x,y,z)":>11}  '
          f'{"Rot":>3}  {"Reward":>7}  {"Ratio":>6}  {"CoG":>6}')
    print('=' * 72)

    while not done:
        mask  = obs['mask']
        valid = np.where(mask)[0]
        if len(valid) == 0:
            print('All actions masked — episode terminated.')
            break

        # policy forward
        obs_t  = torch.as_tensor(obs['obs'], dtype=torch.float32).unsqueeze(0)
        mask_t = torch.as_tensor(mask,       dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            result = policy(Batch(obs=Batch(obs=obs_t, mask=mask_t)))
        action = result.act.item()

        # capture state BEFORE step
        item_window = [it for it in raw_env.item_window if it is not None]
        candidates  = raw_env.candidates.copy()
        hmap_before = raw_env.container.heightmap.copy()
        wmap_before = raw_env.container.weightmap.copy()

        # decode action
        per_item  = k_placement * 2
        item_idx  = action // per_item
        remainder = action % per_item
        orient    = remainder // k_placement
        ems_idx   = remainder % k_placement

        item      = raw_env.item_window[item_idx]
        l, w, h, weight = int(item[0]), int(item[1]), int(item[2]), float(item[3])
        item_size = [w, l, h] if orient == 1 else [l, w, h]

        cand_row = candidates[item_idx]
        pos = [int(cand_row[ems_idx, 0]),
               int(cand_row[ems_idx, 1]),
               int(cand_row[ems_idx, 2])]

        # step
        obs_next, reward, terminated, truncated, info = env.step(action)
        done          = terminated or truncated
        total_reward += reward
        step_num     += 1

        print(f'{step_num:>4}  '
              f'({item_size[0]:2d},{item_size[1]:2d},{item_size[2]:2d},{weight:5.1f}kg)  '
              f'({pos[0]:2d},{pos[1]:2d},{pos[2]:2d})  '
              f'{"R" if orient else " ":>3}  '
              f'{reward:>7.4f}  '
              f'{info["ratio"]:>6.4f}  '
              f'{info["cog_offset"]:>6.4f}')

        steps.append({
            'step':             step_num,
            'item_raw':         item,
            'item_placed':      tuple(item_size) + (weight,),
            'orientation':      orient,
            'pos_x':            pos[0],
            'pos_y':            pos[1],
            'pos_z':            pos[2],
            'action':           action,
            'item_idx':         item_idx,
            'ems_idx':          ems_idx,
            'reward':           reward,
            'ratio':            info['ratio'],
            'weight_ratio':     info['weight_ratio'],
            'cog_offset':       info['cog_offset'],
            'height_std':       info['height_std'],
            'net_stable':       info['net_stable'],
            'items_placed':     info['counter'],
            'item_window':      item_window,
            'obs_flat':         obs['obs'].tolist(),
            'mask_valid_count': int(sum(mask)),
            'mask_total':       len(mask),
            'heightmap_before': hmap_before.tolist(),
            'weightmap_before': wmap_before.tolist(),
        })

        obs = obs_next

        if vtk_ok:
            color = PALETTE[step_num % len(PALETTE)]
            add_box_to_scene(renderer, vtk_window, colors,
                             pallet_size, max_H, item_size, pos, color)
            png = os.path.join(OUTPUT_DIR, f'step_{step_num:03d}.png')
            capture_screenshot(vtk_window, png)
            png_paths.append(png)

    # ── Summary ───────────────────────────────────────────────────
    container = raw_env.container
    hmap      = container.heightmap
    wmap      = container.weightmap
    tw        = max(container.total_weight, 1e-9)
    cog_x     = sum(b.weight * (b.pos_x + b.size_x / 2) for b in container.boxes) / tw
    cog_y     = sum(b.weight * (b.pos_y + b.size_y / 2) for b in container.boxes) / tw

    print('=' * 72)
    print()
    print('EPISODE SUMMARY')
    print(f'  Items packed   : {info["counter"]}')
    print(f'  Volume ratio   : {info["ratio"]:.4f}')
    print(f'  Weight ratio   : {info["weight_ratio"]:.4f}')
    print(f'  CoG offset     : {info["cog_offset"]:.4f}  (0=centred)')
    print(f'  Height std     : {info["height_std"]:.4f}  (0=flat)')
    print(f'  Net stable     : {bool(info["net_stable"])}')
    print(f'  Total reward   : {total_reward:.4f}')

    # ── Write log ─────────────────────────────────────────────────
    log_path = os.path.join(OUTPUT_DIR, 'episode_log.txt')
    with open(log_path, 'w') as f:

        f.write('PALLET PACKING — EPISODE LOG\n')
        f.write('=' * 72 + '\n\n')

        f.write('CONFIG\n')
        f.write(f'  config file      : {CONFIG_FILE}\n')
        f.write(f'  checkpoint       : {CHECKPOINT}\n')
        f.write(f'  pallet size      : {pallet_size}\n')
        f.write(f'  max_H            : {max_H}\n')
        f.write(f'  net_margin       : {net_margin}\n')
        f.write(f'  k_max            : {k_max}\n')
        f.write(f'  k_placement      : {k_placement}\n')
        f.write(f'  rotation enabled : {args.env.rot}\n')
        f.write(f'  enforce_heavy    : {args.env.get("enforce_heavy_bottom", False)}\n')
        if fixed_items:
            f.write(f'\nINPUT ITEMS  ({INPUT_FILE})\n')
            for i, it in enumerate(fixed_items):
                f.write(f'  {i+1:>2}: l={it[0]:.0f}  w={it[1]:.0f}  '
                        f'h={it[2]:.0f}  weight={it[3]:.1f} kg\n')
        else:
            f.write('\nINPUT ITEMS  : random (WeightedBoxCreator)\n')

        f.write('\n\nSTEP-BY-STEP\n')
        f.write('=' * 72 + '\n')

        for s in steps:
            f.write(f'\n--- Step {s["step"]} ---\n')
            f.write(f'  Input item (from window)   : {s["item_raw"]}\n')
            f.write(f'  Placed dimensions          : {s["item_placed"]}\n')
            orientation_str = '90 deg' if s['orientation'] else '0 deg (no rotation)'
            f.write(f'  Orientation                : {orientation_str}\n')
            f.write(f'  Position (x, y, z)         : ({s["pos_x"]}, {s["pos_y"]}, {s["pos_z"]})\n')
            f.write(f'  Action index               : {s["action"]}\n')
            f.write(f'  Item slot index            : {s["item_idx"]}\n')
            f.write(f'  EMS candidate index        : {s["ems_idx"]}\n')
            f.write(f'  Reward                     : {s["reward"]:.6f}\n')
            f.write(f'  Volume ratio               : {s["ratio"]:.6f}\n')
            f.write(f'  Weight ratio               : {s["weight_ratio"]:.6f}\n')
            f.write(f'  CoG offset                 : {s["cog_offset"]:.6f}\n')
            f.write(f'  Height std                 : {s["height_std"]:.6f}\n')
            f.write(f'  Net stable                 : {s["net_stable"]}\n')
            f.write(f'  Items placed so far        : {s["items_placed"]}\n')
            f.write(f'  Item window at this step   : {s["item_window"]}\n')
            f.write(f'  Valid actions              : {s["mask_valid_count"]} / {s["mask_total"]}\n')
            f.write('\n  Heightmap before placement (y descending, each cell = height):\n')
            hm = np.array(s['heightmap_before'])
            for y in range(pallet_size[1]-1, -1, -1):
                row = '    ' + ' '.join(f'{hm[x,y]:3d}' for x in range(pallet_size[0]))
                f.write(row + '\n')
            f.write('\n  Weightmap before placement (kg per cell):\n')
            wm = np.array(s['weightmap_before'])
            for y in range(pallet_size[1]-1, -1, -1):
                row = '    ' + ' '.join(f'{wm[x,y]:6.2f}' for x in range(pallet_size[0]))
                f.write(row + '\n')
            f.write('\n  Observation vector (first 30 values):\n')
            f.write(f'    {[round(v,3) for v in s["obs_flat"][:30]]} ...\n')

        f.write('\n\n' + '=' * 72 + '\n')
        f.write('FINAL STATE\n\n')

        f.write('Heightmap (y descending):\n')
        for y in range(pallet_size[1]-1, -1, -1):
            row = '  ' + ' '.join(f'{hmap[x,y]:3d}' for x in range(pallet_size[0]))
            f.write(row + '\n')

        f.write('\nWeightmap kg per cell (y descending):\n')
        for y in range(pallet_size[1]-1, -1, -1):
            row = '  ' + ' '.join(f'{wmap[x,y]:6.2f}' for x in range(pallet_size[0]))
            f.write(row + '\n')

        f.write('\nCentre of gravity\n')
        f.write(f'  CoG    : ({cog_x:.3f}, {cog_y:.3f})\n')
        f.write(f'  Centre : ({pallet_size[0]/2:.1f}, {pallet_size[1]/2:.1f})\n')
        f.write(f'  Offset : {info["cog_offset"]:.4f} (normalised)\n')

        f.write('\nPlaced boxes\n')
        f.write(f'  {"#":>3}  {"sx":>4} {"sy":>4} {"sz":>4}  '
                f'{"px":>4} {"py":>4} {"pz":>4}  {"weight (kg)":>11}\n')
        f.write('  ' + '-'*52 + '\n')
        for i, b in enumerate(container.boxes):
            f.write(f'  {i+1:>3}  {b.size_x:>4} {b.size_y:>4} {b.size_z:>4}  '
                    f'{b.pos_x:>4} {b.pos_y:>4} {b.pos_z:>4}  {b.weight:>11.3f}\n')

        f.write('\nEpisode summary\n')
        f.write(f'  Items packed   : {info["counter"]}\n')
        f.write(f'  Volume ratio   : {info["ratio"]:.4f}\n')
        f.write(f'  Weight ratio   : {info["weight_ratio"]:.4f}\n')
        f.write(f'  CoG offset     : {info["cog_offset"]:.4f}\n')
        f.write(f'  Height std     : {info["height_std"]:.4f}\n')
        f.write(f'  Net stable     : {bool(info["net_stable"])}\n')
        f.write(f'  Total reward   : {total_reward:.4f}\n')

    print(f'\nLog written : {log_path}')

    # ── GIF ───────────────────────────────────────────────────────
    if png_paths:
        try:
            from PIL import Image
            frames   = [Image.open(p) for p in png_paths]
            gif_path = os.path.join(OUTPUT_DIR, 'packing_sequence.gif')
            frames[0].save(
                gif_path, save_all=True,
                append_images=frames[1:],
                duration=GIF_DELAY, loop=0
            )
            print(f'GIF saved  : {gif_path}  ({len(frames)} frames)')
            print(f'PNGs saved : {len(png_paths)} frames in {OUTPUT_DIR}/')
        except ImportError:
            print('Pillow not installed — GIF skipped. Install with: pip install Pillow')

    # ── Keep window open ──────────────────────────────────────────
    if vtk_ok and LIVE_RENDER:
        print('\nPress Q in the VTK window to exit.')
        interactor.Start()


if __name__ == '__main__':
    main()
