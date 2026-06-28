import sys
sys.path.insert(0, '.')
import numpy as np
from envs.Packing.palletContainer import PalletContainer
from envs.Packing.ems import compute_ems

pc = PalletContainer([20, 20], 15, net_margin=2)

# Check what EMSs are generated on empty pallet
heightmap = pc.heightmap.copy()
all_ems = compute_ems(heightmap, container_h=15)
print('EMSs found on empty pallet:', len(all_ems))
for e in all_ems:
    print('  EMS:', e)

# Manually check the net margin check for item (3,3,2)
print()
print('Manual check for item (3,3,2):')
for e in all_ems:
    bx, by, bz = 3, 3, 2
    m = pc.net_margin
    print('  EMS:', e)
    print('    ems[0]=%d < m=%d ? %s' % (e[0], m, e[0] < m))
    print('    ems[1]=%d < m=%d ? %s' % (e[1], m, e[1] < m))
    print('    ems[0]+bx=%d > L-m=%d ? %s' % (e[0]+bx, pc.pallet_L-m, e[0]+bx > pc.pallet_L-m))
    print('    ems[1]+by=%d > W-m=%d ? %s' % (e[1]+by, pc.pallet_W-m, e[1]+by > pc.pallet_W-m))
