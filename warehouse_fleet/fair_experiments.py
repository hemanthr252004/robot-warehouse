"""Equal-budget comparison with common tuning, ablations and paired statistics (no ROS).

  python3 -m warehouse_fleet.fair_experiments --out results_fair/

Fairness rules
- Budget: every method may make at most BUDGET calls to the objective.  Calls are counted
  inside Problem.score, including calls on SVCA sub-problems.  A method that reaches
  the cap returns its best allocation so far.  Methods that finish early use fewer calls.
- Tuning: the premium weight of the objective is chosen from TUNE_GRID per method, on training
  instances only, by mean (makespan + premium mean finish).  The same grid for every method.
- Held-out: TEST_SEEDS, never used for tuning.  Scores are reported with the common benchmark
  weights.  Paired Wilcoxon tests against SVCA + WCPGA, Holm correction across comparisons.
"""
import argparse
import copy
import json
import math
import os
import random
import statistics as st
import time

from warehouse_fleet import algorithms as alg
from warehouse_fleet.allocation import Allocator
from warehouse_fleet.config import load_config
from warehouse_fleet.experiments import make_instance, holm, wilcoxon_p
from warehouse_fleet.roads import RoadNetwork

BUDGET = 12000
TRAIN_SEEDS = list(range(100, 120))     # 20 training instances
TEST_SEEDS = list(range(200, 260))      # 60 held-out instances
TUNE_GRID = [0.5, 1.0, 2.0]
METHODS = {
    'svca_wcpga':       ('svca_wcpga', {}),
    'ga_pso':           ('ga_pso', {}),
    'optics_nsga2':     ('optics_nsga2', {}),
    'mappo':            ('mappo', {}),
}
REFERENCE = 'svca_wcpga'


class _Budget(Exception):
    pass


_ORIG_SCORE = alg.Problem.score
_STATE = {'top': None, 'n': 0, 'budget': BUDGET, 'best': (math.inf, None)}


def _counting_score(self, assign):
    st_ = _STATE
    st_['n'] += 1
    s = _ORIG_SCORE(self, assign)
    if self is st_['top'] and s < st_['best'][0]:
        st_['best'] = (s, list(assign))
    if st_['n'] >= st_['budget']:
        raise _Budget()
    return s


def run_capped(prob, method, seed, prio):
    algo, extra_cfg = METHODS[method]
    top = copy.copy(prob)
    top.w = dict(prob.w, priority=prio)
    _STATE.update(top=top, n=0, budget=BUDGET, best=(math.inf, None))
    alg.Problem.score = _counting_score
    cfg = {}
    cfg.update(copy.deepcopy(extra_cfg))
    t0 = time.perf_counter()
    capped = False
    try:
        try:
            assign = alg.solve(top, algo, cfg, seed=seed)['assign']
        except _Budget:
            capped = True
            assign = _STATE['best'][1] or [0] * prob.T
    finally:
        alg.Problem.score = _ORIG_SCORE
    dt = time.perf_counter() - t0
    m = prob.evaluate(assign)                    # common weights for reporting
    return {'score': m['score'], 'makespan': m['makespan'], 'prem': m['premium_mean'],
            'cv': m['cv'], 'penalty': m['penalty'],
            'feasible': m['penalty'] == 0 and sum(len(q) for q in m['queues']) == len(prob.active),
            'evals': _STATE['n'], 'capped': capped, 'time': dt}


def tune(al, seeds):
    out = {}
    for method in METHODS:
        table = {}
        for w in TUNE_GRID:
            vals = []
            for s in seeds:
                prob, _ = make_instance(al, s)
                r = run_capped(prob, method, s, w)
                vals.append(r['makespan'] + r['prem'])
            table[w] = st.mean(vals)
        out[method] = {'grid': table, 'chosen': min(table, key=table.get)}
    return out


def held_out(al, seeds, chosen):
    rows = []
    for s in seeds:
        prob, meta = make_instance(al, s)
        for method in METHODS:
            r = run_capped(prob, method, s, chosen[method])
            rows.append(dict(meta, method=method, prio=chosen[method], **r))
    return rows


def summarise(rows):
    by = {m: {r['seed']: r for r in rows if r['method'] == m} for m in METHODS}
    seeds = sorted(by[REFERENCE])
    summary = {}
    for m in METHODS:
        rs = [by[m][s] for s in seeds]
        summary[m] = {
            'score_mean': st.mean(r['score'] for r in rs),
            'score_sd': st.pstdev(r['score'] for r in rs),
            'makespan_mean': st.mean(r['makespan'] for r in rs),
            'prem_mean': st.mean(r['prem'] for r in rs),
            'evals_mean': st.mean(r['evals'] for r in rs),
            'capped_frac': st.mean(1.0 if r['capped'] else 0.0 for r in rs),
            'feasible_frac': st.mean(1.0 if r['feasible'] else 0.0 for r in rs),
            'time_mean': st.mean(r['time'] for r in rs),
        }
    comps = []
    x = [by[REFERENCE][s]['score'] for s in seeds]
    for m in METHODS:
        if m == REFERENCE:
            continue
        y = [by[m][s]['score'] for s in seeds]
        comps.append({'vs': m, 'mean_diff': st.mean(a - b for a, b in zip(x, y)),
                      'wins': sum(1 for a, b in zip(x, y) if a < b - 1e-9),
                      'losses': sum(1 for a, b in zip(x, y) if a > b + 1e-9),
                      'p': wilcoxon_p(x, y)})
    pv = [c['p'] if c['p'] is not None else 1.0 for c in comps]
    for c, adj in zip(comps, holm(pv)):
        c['p_holm'] = adj
    return summary, comps


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results_fair')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    al = Allocator(load_config(), RoadNetwork(load_config()))

    tuning = tune(al, TRAIN_SEEDS)
    chosen = {m: tuning[m]['chosen'] for m in METHODS}
    print('tuning on %d training instances (budget %d calls per run):' % (len(TRAIN_SEEDS), BUDGET))
    for m in METHODS:
        print('  %-18s chosen premium weight %.1f  grid %s' % (
            m, chosen[m], {k: round(v, 1) for k, v in tuning[m]['grid'].items()}))

    rows = held_out(al, TEST_SEEDS, chosen)
    summary, comps = summarise(rows)
    print('\nheld-out, %d instances, equal budget %d:' % (len(TEST_SEEDS), BUDGET))
    for m in METHODS:
        v = summary[m]
        print('  %-18s score %.1f (sd %.1f)  makespan %.1f  premium %.1f  evals %.0f  capped %.2f  feasible %.2f  time %.2fs' % (
            m, v['score_mean'], v['score_sd'], v['makespan_mean'], v['prem_mean'], v['evals_mean'],
            v['capped_frac'], v['feasible_frac'], v['time_mean']))
    print('\npaired vs %s (negative diff = %s better):' % (REFERENCE, REFERENCE))
    for c in comps:
        print('  vs %-18s diff %+.2f  wins %d losses %d  p %s  p(Holm) %.4f' % (
            c['vs'], c['mean_diff'], c['wins'], c['losses'],
            ('%.4f' % c['p']) if c['p'] is not None else 'n/a', c['p_holm']))

    with open(os.path.join(a.out, 'tuning.json'), 'w') as f:
        json.dump(tuning, f, indent=1, default=str)
    with open(os.path.join(a.out, 'heldout_rows.json'), 'w') as f:
        json.dump(rows, f, indent=1, default=str)
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump({'budget': BUDGET, 'chosen': chosen, 'summary': summary, 'comparisons': comps},
                  f, indent=1, default=str)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
