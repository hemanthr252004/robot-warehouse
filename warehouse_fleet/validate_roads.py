"""Check the road network against the real occupancy grid.

Run:  python3 -m warehouse_fleet.validate_roads
Reports every node / road segment that touches an obstacle, whether every task can be reached
from every base station, and the round-trip road length of each task.
"""
import math
import sys

from warehouse_fleet.config import load_config, make_grid
from warehouse_fleet.roads import RoadNetwork


def main():
    cfg = load_config()
    roads = RoadNetwork(cfg)
    grid = make_grid(cfg)
    problems = 0
    for a, b, p in roads.check(grid.is_free):
        problems += 1
        if a == b:
            print('BLOCKED node   %-12s at (%.2f, %.2f)' % (a, p[0], p[1]))
        else:
            print('BLOCKED road   %-12s -> %-12s first blocked point (%.2f, %.2f)'
                  % (a, b, p[0], p[1]))
    for r in cfg['robots']:
        for t in cfg['tasks']:
            if not math.isfinite(roads.dist('home:%s' % r['name'], 'task:%d' % t['id'])):
                problems += 1
                print('UNREACHABLE    task %d from %s' % (t['id'], r['name']))
    print('\nround trip base -> task -> base (m), robot1 / robot5:')
    for t in cfg['tasks']:
        n = 'task:%d' % t['id']
        d1 = 2 * roads.dist('home:robot1', n)
        d5 = 2 * roads.dist('home:robot5', n)
        print('  task %2d   %5.1f / %5.1f' % (t['id'], d1, d5))
    print('\n%d robots, %d tasks, %d road segments, %d problems'
          % (len(cfg['robots']), len(cfg['tasks']), len(roads.links), problems))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
