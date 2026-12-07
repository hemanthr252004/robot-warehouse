"""Instance generator, paired statistics, and the robot-failure recovery test (no ROS).

  python3 -m warehouse_fleet.experiments --out results/

- make_instance: subsets of the 40 configured task sites (20, 30 or 40 tasks), 3 or 5 robots,
  random task weights and 25% premium tasks.  Seeds are chosen by the caller.
- run_one / summarise: per-instance scores, paired Wilcoxon tests and Holm correction
  (reference: SVCA + WCPGA).
- failure_trial: the robot with the longest queue fails halfway through its queue; the remaining
  tasks are reallocated among the survivors by the same algorithm.

For the equal-budget comparison and ablations, use warehouse_fleet.fair_experiments.
"""
import argparse
import json
import math
import os
import random
import statistics as st

from warehouse_fleet import algorithms as alg
from warehouse_fleet.allocation import Allocator
from warehouse_fleet.config import load_config
from warehouse_fleet.roads import RoadNetwork

TEST_SEEDS = list(range(200, 260))
COMPARED = ['svca_wcpga', 'optics_nsga2', 'mappo', 'our_hybrid']
REFERENCE = 'svca_wcpga'


def make_instance(al, seed):
    rng = random.Random(seed)
    n_tasks = [20, 30, 40][seed % 3]
    n_robots = [3, 5][(seed // 3) % 2]
    ids = sorted(rng.sample(sorted(al.tasks), n_tasks))
    dedicated = [i for i, r in enumerate(al.robot_cfg) if r.get('premium_dedicated')]
    chosen = set(rng.sample(dedicated, 1))
    rest = [i for i in range(len(al.robot_cfg)) if i not in chosen]
    chosen |= set(rng.sample(rest, n_robots - 1))
    chosen = sorted(chosen)
    robots = [{'name': al.robot_cfg[i]['name'], 'speed': al.robot_cfg[i]['speed'],
               'payload': al.robot_cfg[i].get('payload_kg', 99)} for i in chosen]
    max_payload = max(r['payload'] for r in robots)
    prem_robots = [j for j, i in enumerate(chosen) if al.robot_cfg[i].get('premium_dedicated')]
    tasks, rt_nodes = [], []
    for t in ids:
        tasks.append({'id': t, 'weight': float(min(rng.randint(1, 4), max_payload)),
                      'premium': rng.random() < 0.25, 'xy': al.tasks[t]})
        rt_nodes.append(al.task_node[t])
    rt = []
    for i in chosen:
        home = 'home:%s' % al.robot_cfg[i]['name']
        row = []
        for n in rt_nodes:
            d = al.roads.dist(home, n) + al.roads.dist(n, home)
            row.append(d if math.isfinite(d) else math.inf)
        rt.append(row)
    prob = alg.Problem(robots, tasks, rt, None, weights=al.ac.get('weights'),
                       dwell=al.dwell, wait=al.wait, premium_robots=prem_robots)
    return prob, {'seed': seed, 'n_tasks': n_tasks, 'n_robots': n_robots}


def run_one(prob, algo, cfg, seed):
    r = alg.solve(prob, algo, cfg, seed=seed)
    m = r['metrics']
    return {'score': m['score'], 'makespan': m['makespan'], 'prem': m['premium_mean'],
            'cv': m['cv'], 'penalty': m['penalty'], 'time': r['runtime_s'],
            'feasible': m['penalty'] == 0 and sum(len(q) for q in m['queues']) == len(prob.active)}


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running, m = [0.0] * len(pvals), 0.0, len(pvals)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def wilcoxon_p(x, y):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    if all(a == b for a, b in zip(x, y)):
        return 1.0
    return float(wilcoxon(x, y).pvalue)


def held_out(al, seeds):
    rows = []
    for s in seeds:
        prob, meta = make_instance(al, s)
        for a in COMPARED:
            rows.append(dict(meta, algo=a, **run_one(prob, a, dict(al.ac), s)))
    return rows


def summarise(rows):
    by = {a: {r['seed']: r for r in rows if r['algo'] == a} for a in COMPARED}
    seeds = sorted(by[REFERENCE])
    summary, comps = {}, []
    for a in COMPARED:
        rs = [by[a][s] for s in seeds]
        summary[a] = {'score_mean': st.mean(r['score'] for r in rs),
                      'score_sd': st.pstdev(r['score'] for r in rs),
                      'makespan_mean': st.mean(r['makespan'] for r in rs),
                      'prem_mean': st.mean(r['prem'] for r in rs),
                      'time_mean': st.mean(r['time'] for r in rs),
                      'feasible_frac': st.mean(1.0 if r['feasible'] else 0.0 for r in rs)}
    x = [by[REFERENCE][s]['score'] for s in seeds]
    for a in COMPARED:
        if a == REFERENCE:
            continue
        y = [by[a][s]['score'] for s in seeds]
        comps.append({'vs': a, 'mean_diff': st.mean(p - q for p, q in zip(x, y)),
                      'wins': sum(1 for p, q in zip(x, y) if p < q - 1e-9),
                      'losses': sum(1 for p, q in zip(x, y) if p > q + 1e-9),
                      'p': wilcoxon_p(x, y)})
    pv = [c['p'] if c['p'] is not None else 1.0 for c in comps]
    for c, adj in zip(comps, holm(pv)):
        c['p_holm'] = adj
    return summary, comps


def failure_trial(al, seed, algo, cfg):
    prob, meta = make_instance(al, seed)
    base = alg.solve(prob, algo, cfg, seed=seed)
    assign = base['assign']
    per = prob.queues(assign)
    fr = max(range(prob.R), key=lambda q: (len(per[q]), -q))
    queue = per[fr]
    orphans = queue[len(queue) // 2:]
    if not orphans:
        return None
    survivors = [q for q in range(prob.R) if q != fr]
    sub = alg._sub_problem(prob, survivors, orphans)
    rec = alg.solve(sub, algo, cfg, seed=seed)
    new = list(assign)
    for i, t in enumerate(orphans):
        new[t] = survivors[rec['assign'][i]]
    m0, m1 = prob.evaluate(assign), prob.evaluate(new)
    return dict(meta, algo=algo, failed_robot=fr, orphans=len(orphans),
                recovery_time=rec['runtime_s'], feasible=m1['penalty'] == 0,
                makespan_before=m0['makespan'], makespan_after=m1['makespan'],
                prem_after=m1['premium_mean'])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    cfg = load_config()
    al = Allocator(cfg, RoadNetwork(cfg))
    rows = held_out(al, TEST_SEEDS)
    summary, comps = summarise(rows)
    print('held-out (%d instances, default budgets):' % len(TEST_SEEDS))
    for k, v in summary.items():
        print('  %-14s score %.1f  makespan %.1f  premium %.1f  time %.2fs  feasible %.2f' % (
            k, v['score_mean'], v['makespan_mean'], v['prem_mean'], v['time_mean'], v['feasible_frac']))
    print('paired vs %s:' % REFERENCE)
    for c in comps:
        print('  vs %-14s diff %+.2f  wins %d losses %d  p(Holm) %.4f' % (
            c['vs'], c['mean_diff'], c['wins'], c['losses'], c['p_holm']))
    fail_rows = []
    for s in TEST_SEEDS[:30]:
        for algo in [REFERENCE]:
            r = failure_trial(al, s, algo, dict(al.ac))
            if r:
                fail_rows.append(r)
    print('robot failure at half-queue, %d trials:' % len(fail_rows))
    for algo in [REFERENCE]:
        rs = [r for r in fail_rows if r['algo'] == algo]
        print('  %-14s recovery %.3fs  feasible %.2f  makespan %.1f -> %.1f' % (
            algo, st.mean(r['recovery_time'] for r in rs), st.mean(1.0 if r['feasible'] else 0.0 for r in rs),
            st.mean(r['makespan_before'] for r in rs), st.mean(r['makespan_after'] for r in rs)))
    with open(os.path.join(a.out, 'heldout_rows.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump({'summary': summary, 'comparisons': comps, 'failure_rows': fail_rows}, f, indent=1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
