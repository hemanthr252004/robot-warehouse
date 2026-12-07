"""Unit checks for the allocation algorithms (no ROS).

Run:  PYTHONPATH=. python3 test/test_algorithms.py
"""
import random

from warehouse_fleet import algorithms as alg
from warehouse_fleet.allocation import Allocator
from warehouse_fleet.config import load_config
from warehouse_fleet.experiments import make_instance
from warehouse_fleet.roads import RoadNetwork


def _allocator():
    cfg = load_config()
    return Allocator(cfg, RoadNetwork(cfg))


def test_every_algorithm_is_feasible_on_a_40_task_instance():
    al = _allocator()
    prob, meta = make_instance(al, 101)  # 40 tasks, 5 robots
    assert prob.T == 40 and prob.R == 5, (prob.T, prob.R)
    for name in alg.ORDER:
        r = alg.solve(prob, name, al.ac, seed=7)
        m = r['metrics']
        assert m['penalty'] == 0, (name, m['penalty'])
        assert all(prob.elig[r['assign'][t]][t] for t in prob.active), name


def test_sub_problem_lift_is_exact():
    """A sub-problem solution lifted back to the full problem keeps its schedule exactly."""
    al = _allocator()
    prob, _ = make_instance(al, 101)
    robots = [0, 2, 4]
    tasks = [t for t in prob.active if any(prob.elig[r][t] for r in robots)][:12]
    sub = alg._sub_problem(prob, robots, tasks)
    rng = random.Random(3)
    a_sub = sub.repair([rng.randrange(sub.R) for _ in tasks], rng)
    full = alg._lift(a_sub, robots, tasks, [0] * prob.T)
    for i, t in enumerate(tasks):
        assert full[t] == robots[a_sub[i]]
        assert abs(sub.tm[a_sub[i]][i] - prob.tm[robots[a_sub[i]]][t]) < 1e-9


if __name__ == '__main__':
    test_every_algorithm_is_feasible_on_a_40_task_instance()
    test_sub_problem_lift_is_exact()
    print('OK')
