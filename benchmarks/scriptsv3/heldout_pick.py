#!/usr/bin/python3
# Prints the fastest static placements of an app/size from its heldstatic*/heldsplit* files:
# "<split> <policy>" lines, best by GPU time and best by wall time (one line if they agree)
# usage: heldout_pick.py <app> <psize GB>
import glob
import re
import sys

import config

app, gb = sys.argv[1:3]
runs = []
for path in glob.glob(f'{config.BENCHDIR}/strategied/{app}/{app.lower()}_held*_numa_pref.data'):
    m = re.search(r'_held(static|split([\d.]+))_numa', path)
    if not m:
        continue
    for block in re.split(r'^(?=\./)', open(path).read(), flags=re.M)[1:]:
        words = block.split('\n', 1)[0].split()
        gpu, wall = (re.search(k + r': ([\d.]+)', block) for k in ('GPU Runtime', 'Wall time'))
        if words[1] == gb and gpu and wall and 'did not time out' in block:
            runs.append((float(gpu[1]), float(wall[1]), m[2] or '0', words[words.index('-p') + 1]))
if runs:
    for split, policy in dict.fromkeys(min(runs, key=lambda r: r[i])[2:] for i in (0, 1)):
        print(split, policy)
