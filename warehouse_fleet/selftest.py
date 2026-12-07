"""No-ROS self-test: runs a complete mission in the built-in simulator and prints the KPI report.

    python3 -m warehouse_fleet.selftest [--tasks 30] [--algo hybrid] [--seed 7]

Uses config/fleet.yaml and maps/<pgm>.  Checks the layout first, so it is also a quick way to see
whether your roads / task bays are valid on the real map.
"""
import argparse
import sys

from warehouse_fleet import algorithms as alg
from warehouse_fleet.config import load_config, make_grid
from warehouse_fleet.headless_sim import simulate
from warehouse_fleet.kpi import format_report
from warehouse_fleet.roads import RoadNetwork


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=int, default=30, help='run tasks 1..N')
    ap.add_argument('--algo', default='svca_wcpga', choices=alg.ORDER)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--config', default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    grid = make_grid(cfg)
    roads = RoadNetwork(cfg)
    bad = roads.check(grid.is_free)
    print('layout: %d robots, %d tasks, %d road links, %d blocked spots' % (
        len(cfg['robots']), len(cfg['tasks']), len(roads.links), len(bad)))
    for x, y, p in bad[:10]:
        print('  BLOCKED %s -> %s near (%.2f, %.2f)' % (x, y, p[0], p[1]))
    n = min(a.tasks, len(cfg['tasks']))
    r = simulate(cfg, a.algo, task_ids=list(range(1, n + 1)), seed=a.seed, grid=grid)
    print(format_report(r['summary'], r['rows']))
    print('simulated %.0f s | robot contacts (< 0.5 m): %d | closest approach %.2f m | '
          'waits at base %d | detours %d' % (r['sim_time'], r['contacts'], r['min_dist'],
                                            r['waits'], r['detours']))
    ok = r['finished'] and not bad
    print('SELF-TEST', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
