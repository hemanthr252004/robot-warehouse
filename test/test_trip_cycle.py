"""Trip order check (no ROS): every robot leaves base empty, loads at the task,
carries the load back and unloads at base; no task completes before its unload.

Run:  PYTHONPATH=. python3 test/test_trip_cycle.py
"""
from warehouse_fleet.config import load_config, make_grid
from warehouse_fleet.headless_sim import simulate


def test_trip_order_and_completion():
    cfg = load_config()
    ids = sorted(t['id'] for t in cfg['tasks'])
    res = simulate(cfg, 'svca_wcpga', task_ids=ids, seed=7, grid=make_grid(cfg))
    assert res['summary']['n_done'] == len(ids)
    per_robot = {}
    for e in res['events']:
        if ':' not in e:
            continue
        name, msg = e.split(':', 1)
        if msg.strip().startswith(('leaving base', 'loaded task', 'unloaded task')):
            per_robot.setdefault(name, []).append(msg.strip())
    for name, seq in per_robot.items():
        # each trip: leaving base -> loaded task N -> unloaded task N
        for i in range(0, len(seq), 3):
            leave, load, unload = seq[i:i + 3]
            assert leave.startswith('leaving base for task '), (name, leave)
            tid = leave.rsplit(' ', 1)[1]
            assert load.startswith('loaded task ' + tid + ','), (name, load)
            assert unload == 'unloaded task ' + tid + ' at base', (name, unload)
    print('trip order OK for', ', '.join(sorted(per_robot)))


if __name__ == '__main__':
    test_trip_order_and_completion()
    print('OK')
