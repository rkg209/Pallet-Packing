"""
llm_baseline.py
===============
Runs an LLM (served by Groq's low-latency inference API, OpenAI-compatible)
as a packing agent on the same test cases used by baseline_batch.py and
test_batch.py.

For each item the agent must place, the LLM is shown:
  - Pallet dimensions and the current heightmap (ASCII)
  - The item dimensions (both orientations)
  - A numbered list of feasible placements (EMS-derived)

It outputs JSON with a chosen placement index.  Defaults to running a single
test case (set MAX_CASES) since each case costs real API calls.

CONFIGURE THE VARIABLES BELOW, then run:
    ./gopt_env/bin/python eval/llm_baseline.py

Requires:  pip install openai python-dotenv
           GROK_API_KEY in .env (or environment) — despite the name, this is
           a Groq (groq.com) key (prefix "gsk_"), not xAI's Grok.
"""

import json
import os
import sys

from dotenv import load_dotenv
import numpy as np

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from omegaconf import OmegaConf

# ── EMS from the project ───────────────────────────────────────────────────────
from envs.Packing.ems import compute_ems

# ═══════════════════════════════════════════════════════════════════
# CONFIGURE HERE
# ═══════════════════════════════════════════════════════════════════

CONFIG_FILE     = 'cfg/config.yaml'
TEST_CASES_FILE = 'data/v5_test_cases.txt'     # ← or data/v3_test_cases.txt
RESULTS_FILE    = 'results/llm_results_v3.txt'

GROQ_BASE_URL   = 'https://api.groq.com/openai/v1'
LLM_MODEL       = 'llama-3.1-8b-instant'  # Groq's fastest hosted model → low latency per call
MAX_RETRIES     = 2                       # retries per LLM call on parse error
MAX_CASES       = 1                       # demo default: 1 case (API calls cost money)

# ═══════════════════════════════════════════════════════════════════


# ── Physics engine  (identical to batch_baseline.py) ──────────────────────────

class PhysicsEngine:
    """Heightmap-based physics engine, identical to eval/baseline.py's PhysicsEngine."""

    def __init__(self, L, W, H, net_margin=0):
        self.L          = L
        self.W          = W
        self.H          = H
        self.m          = net_margin
        self.heightmap  = np.zeros((L, W), dtype=np.int32)
        self.packed_vol = 0

    def is_stable(self, sx, sy, px, py, pz):
        if pz == 0:
            return True
        supported = sum(
            1
            for x in range(px, px + sx)
            for y in range(py, py + sy)
            if self.heightmap[x][y] == pz
        )
        return supported >= sx * sy * 0.5

    def check(self, sx, sy, sz, px, py):
        m = self.m
        if px < m or py < m:              return -1
        if px + sx > self.L - m:          return -1
        if py + sy > self.W - m:          return -1
        pz = int(self.heightmap[px: px + sx, py: py + sy].max())
        if pz + sz > self.H:              return -1
        if not self.is_stable(sx, sy, px, py, pz): return -1
        return pz

    def place(self, sx, sy, sz, px, py, pz):
        self.heightmap[px: px + sx, py: py + sy] = np.maximum(
            self.heightmap[px: px + sx, py: py + sy], pz + sz
        )
        self.packed_vol += sx * sy * sz

    def volume_ratio(self):
        return self.packed_vol / (self.L * self.W * self.H)


# ── Placement candidate generation ────────────────────────────────────────────

def get_valid_placements(engine, item_dims):
    """
    Return a list of feasible placements for the item.

    Each entry is a dict:
        orient : 0 = original (l,w), 1 = rotated (w,l)
        sx, sy : footprint after rotation
        px, py : lower-left corner on the pallet
        pz     : z-level (top of current stack at that spot)
    """
    l, w, h = item_dims
    ems_list = compute_ems(engine.heightmap, engine.H)

    placements = []
    seen = set()

    for ems in ems_list:
        x1, y1, z1, x2, y2, z2 = ems
        for orient in range(2):
            sx, sy = (l, w) if orient == 0 else (w, l)
            if sx > (x2 - x1) or sy > (y2 - y1):
                continue
            # try placing at the EMS origin corner
            px, py = x1, y1
            pz = engine.check(sx, sy, h, px, py)
            if pz < 0:
                continue
            key = (orient, px, py)
            if key in seen:
                continue
            seen.add(key)
            placements.append(dict(orient=orient, sx=sx, sy=sy,
                                   px=px, py=py, pz=pz))

    # Deduplicate and sort: prefer lower z, then lower px+py
    placements.sort(key=lambda p: (p['pz'], p['px'] + p['py']))
    return placements


# ── Heightmap → ASCII for LLM context ─────────────────────────────────────────

def heightmap_to_ascii(hm):
    """Render heightmap as a compact grid string (rows = x, cols = y)."""
    rows = []
    for row in hm:
        rows.append(' '.join(f'{v:2d}' for v in row))
    return '\n'.join(rows)


# ── LLM call ──────────────────────────────────────────────────────────────────

def ask_llm(client, engine, item_dims, placements, step, total_items):
    """
    Ask the LLM to choose a placement index.  Returns the chosen index
    (0-based into `placements`) or -1 to skip / give up.
    """
    l, w, h = item_dims
    hm_str  = heightmap_to_ascii(engine.heightmap)

    placement_lines = []
    for i, p in enumerate(placements):
        orient_str = 'original' if p['orient'] == 0 else 'rotated 90°'
        placement_lines.append(
            f"  [{i}] footprint ({p['sx']}×{p['sy']}) orient={orient_str} "
            f"at corner ({p['px']},{p['py']}) z={p['pz']}"
        )
    placements_str = '\n'.join(placement_lines)

    system = (
        "You are a pallet packing expert.  Your job is to choose the best "
        "placement for the next box to maximise total volume utilisation on "
        "the pallet.  Reply with ONLY valid JSON in the exact format shown — "
        "no markdown, no explanation."
    )

    user = f"""\
Pallet: {engine.L} × {engine.W} × {engine.H} (length × width × max_height)
Item {step}/{total_items}: {l}×{w}×{h} (l×w×h, height is always {h})

Current heightmap (rows=length axis, cols=width axis, values=height used):
{hm_str}

Feasible placements ({len(placements)} options):
{placements_str}

Choose the placement index that best fills the pallet (prefer low z-level, \
compact arrangement, and flat top surface).

Reply with exactly this JSON (replace N with your chosen index):
{{"placement_index": N}}

If no placement is acceptable reply with:
{{"placement_index": -1}}
"""

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                max_tokens=64,
                temperature=0,
                messages=[
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': user},
                ],
            )
            raw = response.choices[0].message.content.strip()
            # Strip markdown fences if the model adds them
            if raw.startswith('```'):
                raw = raw.split('```')[1]
                if raw.startswith('json'):
                    raw = raw[4:]
                raw = raw.strip()
            data = json.loads(raw)
            idx  = int(data['placement_index'])
            if idx == -1:
                return -1
            if 0 <= idx < len(placements):
                return idx
            # out-of-range → retry, no sleep needed (not rate-limit related)
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

    return 0   # fallback: first valid placement


# ── Single episode ─────────────────────────────────────────────────────────────

def llm_pack(client, items, L, W, H, net_margin, verbose=False):
    """Pack items in order, asking the LLM to choose a placement at each step."""
    engine  = PhysicsEngine(L, W, H, net_margin)
    n_items = len(items)

    for step, item in enumerate(items, 1):
        l, w, h = int(item[0]), int(item[1]), int(item[2])
        placements = get_valid_placements(engine, (l, w, h))

        if not placements:
            if verbose:
                print(f'  step {step}: no valid placements — stopping')
            break

        idx = ask_llm(client, engine, (l, w, h), placements, step, n_items)

        if idx == -1:
            if verbose:
                print(f'  step {step}: LLM chose to skip — stopping')
            break

        p = placements[idx]
        engine.place(p['sx'], p['sy'], h, p['px'], p['py'], p['pz'])
        if verbose:
            print(f'  step {step}: placed {l}×{w}×{h} '
                  f'at ({p["px"]},{p["py"]}) z={p["pz"]} '
                  f'orient={p["orient"]}  '
                  f'vol={engine.volume_ratio():.4f}')

    return engine.volume_ratio()


# ── Test-case parser (identical to batch_baseline.py) ─────────────────────────

def parse_test_cases(path):
    """Parse a multi-case test file into a list of (case_id, desc, items) tuples."""
    cases = []
    current_id    = None
    current_items = []
    current_desc  = ''

    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            if line.startswith('#'):
                text        = line[1:].strip()
                first_token = text.split(':')[0].strip() if ':' in text else ''
                is_header   = (
                    first_token.startswith('TC-') or
                    (len(first_token) >= 4 and first_token[0] == 'V'
                     and first_token[1].isalpha() and first_token[2] == '-')
                )
                if is_header:
                    if current_id and current_items:
                        cases.append((current_id, current_desc, current_items))
                    current_id   = first_token
                    current_desc = (text.split(':')[1].strip()
                                    if ':' in text else text)
                    current_desc = current_desc.split('|')[0].strip()
                    current_items = []
                continue

            parts = line.split()
            if len(parts) == 4:
                try:
                    item = (int(parts[0]), int(parts[1]),
                            int(parts[2]), float(parts[3]))
                    current_items.append(item)
                except ValueError:
                    pass

    if current_id and current_items:
        cases.append((current_id, current_desc, current_items))

    return cases


def load_config(config_path):
    """Extract pallet dims and net margin from a config YAML."""
    cfg        = OmegaConf.load(config_path)
    L, W       = int(cfg.env.pallet_size[0]), int(cfg.env.pallet_size[1])
    H          = int(cfg.env.max_H)
    net_margin = int(cfg.env.net_margin)
    return L, W, H, net_margin


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get('GROK_API_KEY', '')
    if not api_key or api_key == 'your_grok_api_key_here':
        print('ERROR: set GROK_API_KEY in .env or environment')
        sys.exit(1)

    import openai
    print(f'API key loaded: {api_key[:10]}... ({len(api_key)} characters)')
    client = openai.OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)

    assert os.path.exists(CONFIG_FILE), f'Config not found: {CONFIG_FILE}'
    L, W, H, net_margin = load_config(CONFIG_FILE)

    assert os.path.exists(TEST_CASES_FILE), \
        f'Test cases file not found: {TEST_CASES_FILE}'
    cases = parse_test_cases(TEST_CASES_FILE)[:MAX_CASES]

    print(f'LLM baseline  model={LLM_MODEL}')
    print(f'Loaded {len(cases)} test case(s) from {TEST_CASES_FILE} (MAX_CASES={MAX_CASES})')
    print(f'Pallet : {L}×{W}×{H}   net_margin={net_margin}')
    print()

    header = (f'{"ID":<8}  {"n":>3}  {"LLM":>8}  description')
    sep    = '-' * 60
    print(header)
    print(sep)

    results = []

    for case_id, desc, items in cases:
        ratio = llm_pack(client, items, L, W, H, net_margin)
        results.append((case_id, desc, len(items), ratio))
        print(f'{case_id:<8}  {len(items):>3}  {ratio:>8.4f}  {desc[:40]}')

    vals = [r[3] for r in results]

    with open(RESULTS_FILE, 'w') as f:
        f.write('LLM BASELINE RESULTS\n')
        f.write('=' * 60 + '\n')
        f.write(f'Model           : {LLM_MODEL}\n')
        f.write(f'Test cases file : {TEST_CASES_FILE}\n')
        f.write(f'Config          : {CONFIG_FILE}\n')
        f.write(f'Pallet          : {L}×{W}×{H}   net_margin={net_margin}\n')
        f.write(f'Total cases     : {len(results)}\n')
        f.write('=' * 60 + '\n\n')

        f.write('SUMMARY STATISTICS\n')
        f.write(f'  mean={np.mean(vals):.4f}  std={np.std(vals):.4f}  '
                f'min={np.min(vals):.4f}  max={np.max(vals):.4f}\n\n')

        f.write(f'{"ID":<8}  {"n":>3}  {"llm":>8}  description\n')
        f.write('-' * 60 + '\n')
        for (case_id, desc, n, ratio) in results:
            f.write(f'{case_id:<8}  {n:>3}  {ratio:>8.4f}  {desc}\n')

        f.write('\n' + '=' * 60 + '\n')
        f.write('COLUMN DEFINITIONS\n')
        f.write('  ID   : test case identifier\n')
        f.write('  n    : number of items in the input sequence\n')
        f.write('  llm  : LLM-chosen EMS placement (volume ratio)\n')

    print()
    print(sep)
    print(f'Results written to : {RESULTS_FILE}')
    print()
    print(f'  Mean={np.mean(vals):.4f}  Std={np.std(vals):.4f}  '
          f'Min={np.min(vals):.4f}  Max={np.max(vals):.4f}')


if __name__ == '__main__':
    main()
