"""Headless mission check (no ROS, no Gazebo): every task completes, no robot contacts.

Run:  python3 test/test_fleet_sim.py      (from the folder that contains warehouse_fleet/)
"""
from warehouse_fleet.config import load_config, make_grid
from warehouse_fleet.headless_sim import simulate


def _run(algorithm):
    cfg = load_config()
    ids = sorted(t['id'] for t in cfg['tasks'])
    res = simulate(cfg, algorithm, task_ids=ids, seed=7, grid=make_grid(cfg))
    return len(ids), res


def _check(algorithm):
    n, res = _run(algorithm)
    s = res['summary']
    assert s['n_tasks'] == n, s['n_tasks']
    assert s['n_done'] == n, '%s: %d of %d tasks done' % (algorithm, s['n_done'], n)
    assert res['finished'], '%s: mission did not finish' % algorithm
    assert res['contacts'] == 0, '%s: %d robot contacts' % (algorithm, res['contacts'])
    print('%-12s done %d/%d  total time %.0fs  contacts %d'
          % (algorithm, s['n_done'], n, s['total_time'], res['contacts']))


def test_svca_wcpga_completes_mission():
    _check('svca_wcpga')


def test_mappo_completes_mission():
    _check('mappo')


if __name__ == '__main__':
    test_svca_wcpga_completes_mission()
    test_mappo_completes_mission()
    print('OK')
