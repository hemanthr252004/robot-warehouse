import random

from warehouse_fleet.allocation import Allocator
from warehouse_fleet.config import load_config
from warehouse_fleet.roads import RoadNetwork
from warehouse_fleet.ga import Problem, _greedy, fitness, run_ga


def _finite(d):
    return d if d == d and d != float('inf') else 1e3


def _problem():
    cfg = load_config()
    a = Allocator(cfg, RoadNetwork(cfg))
    ids = sorted(a.tasks)
    nodes = [a.task_node[t] for t in ids]
    homes = ['home:%s' % r for r in a.robots]
    d_rt = [[_finite(a.roads.dist(h, n) + a.roads.dist(n, h)) for n in nodes] for h in homes]
    d_tt = [[_finite(a.roads.dist(x, y)) if x != y else 0.0 for y in nodes] for x in nodes]
    return cfg, Problem(d_rt, d_tt)


def test_every_task_assigned_exactly_once():
    cfg, prob = _problem()
    res = run_ga(prob, seed=1)
    flat = sorted(t for r in res['routes'] for t in r)
    assert flat == list(range(prob.n_t)) and len(res['routes']) == prob.n_r


def test_ga_beats_greedy_and_random():
    cfg, prob = _problem()
    g = {'w_makespan': 1.0, 'w_total': 0.3}   # same defaults as ga.run_ga
    res = run_ga(prob, seed=1)
    rng = random.Random(0)
    greedy = fitness(prob, *_greedy(prob, rng), g['w_makespan'], g['w_total'])
    rand = min(fitness(prob, [rng.randrange(prob.n_r) for _ in range(prob.n_t)],
                       rng.sample(range(prob.n_t), prob.n_t), g['w_makespan'], g['w_total'])
               for _ in range(3000))
    assert res['fitness'] <= greedy + 1e-6
    assert res['fitness'] < rand
