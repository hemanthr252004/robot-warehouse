"""Benchmark all allocation algorithms on the configured tasks, over several seeds (no ROS).

    python3 -m warehouse_fleet.bench_allocators [--seeds 7 8 9 10 11 12 13]

Prints mean score (lower is better), its gap to the best, mean makespan and premium finish,
workload imbalance (CV), and allocation time.  Mission-level KPIs come from
warehouse_fleet.selftest / headless_sim.
"""
import argparse
import statistics as st

from warehouse_fleet import algorithms as alg
from warehouse_fleet.allocation import Allocator
from warehouse_fleet.config import load_config
from warehouse_fleet.roads import RoadNetwork


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(7, 14)))
    ap.add_argument('--config', default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    al = Allocator(cfg, RoadNetwork(cfg))
    ids = sorted(al.tasks)
    agg = {k: dict(score=[], makespan=[], prem=[], cv=[], ms=[], msgs=[], ok=[]) for k in alg.ORDER}
    for seed in a.seeds:
        prob = al.problem(ids, with_dtt=True)
        for k in alg.ORDER:
            res = alg.solve(prob, k, al.ac, seed=seed)
            m, d = res['metrics'], agg[k]
            d['score'].append(m['score']); d['makespan'].append(m['makespan'])
            d['prem'].append(m['premium_mean']); d['cv'].append(m['cv'])
            d['ms'].append(1000 * res['runtime_s']); d['msgs'].append(res['extra'].get('messages', 0))
            d['ok'].append(m['penalty'] == 0 and sum(len(q) for q in m['queues']) == len(prob.active))
    best = min(st.mean(agg[k]['score']) for k in alg.ORDER)
    print('%-18s %9s %8s %9s %8s %7s %9s %9s %s' % ('algorithm', 'score', 'vs best', 'makespan',
                                                  'prem', 'cv', 'time ms', 'messages', 'feasible'))
    for k in alg.ORDER:
        d, ms = agg[k], st.mean(agg[k]['score'])
        print('%-18s %9.1f %7.2f%% %9.1f %8.1f %7.3f %9.1f %9.0f %s' % (
            alg.LABELS[k], ms, 100 * (ms / best - 1), st.mean(d['makespan']), st.mean(d['prem']),
            st.mean(d['cv']), st.mean(d['ms']), st.mean(d['msgs']), 'all' if all(d['ok']) else 'NO'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
