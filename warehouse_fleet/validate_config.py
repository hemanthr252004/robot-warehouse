"""Check that every robot start and task lies in free space and is reachable.

Run:  ros2 run warehouse_fleet validate_config     (or python3 -m warehouse_fleet.validate_config)
"""
import math
import os
import sys

from warehouse_fleet.config import load_config, make_grid


def main():
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    grid = make_grid(cfg)
    ref = cfg['robots'][0]
    field = grid.dijkstra_field(ref['x'], ref['y'])
    bad = 0
    for kind, items in (('robot', cfg['robots']), ('task', cfg['tasks'])):
        for it in items:
            label = it.get('name', it.get('id'))
            free = grid.is_free(it['x'], it['y'])
            i, j = grid.snap_cell(it['x'], it['y'])
            d = field[j, i]
            ok = free and math.isfinite(d)
            bad += not ok
            print('%-5s %-7s (%6.2f,%6.2f) free=%-5s reach=%s %s' % (
                kind, label, it['x'], it['y'], free,
                '%.1fm' % d if math.isfinite(d) else 'NO', '' if ok else '  <-- FIX'))
    print('%d robots, %d tasks, %d problems' % (len(cfg['robots']), len(cfg['tasks']), bad))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
