"""Allocator: builds the allocation problem from the road network and runs one of
NSGA-II / GA / SVCA / PSO / WCPGA / WCPGA+OPTICS (hybrid)  (no ROS imports).

Costs are real road distances (A*): base -> task -> base, divided by each robot's own speed.
A robot only receives tasks it can carry (weight_kg <= payload_kg).  Premium tasks go only to the
premium-dedicated robots and are queued first.
"""
import math
import random
import time

from warehouse_fleet import algorithms as alg

DONE_STATES = ('done', 'failed', 'cancelled')


class Allocator:
    def __init__(self, cfg, roads):
        self.cfg, self.roads = cfg, roads
        self.ac = cfg.get('allocation', {})
        self.robot_cfg = cfg['robots']
        self.robots = [r['name'] for r in self.robot_cfg]
        self.tasks, self.task_node, self.meta = {}, {}, {}
        self.unassigned = []
        self.assigned = {}
        self.seq = 0
        self.run_id = 0
        self.dwell = float(cfg['control'].get('dwell_time', 2.0))
        self.wait = float(cfg['control'].get('wait_at_base', 3.0))
        self._dtt = {}
        for t in cfg['tasks']:
            self.tasks[t['id']] = (t['x'], t['y'])
            self.task_node[t['id']] = 'task:%d' % t['id']
            self.meta[t['id']] = {'weight': float(t.get('weight_kg', 1)),
                                  'premium': t.get('priority', 'normal') == 'premium'}
        if cfg.get('fleet_manager', {}).get('preload_tasks', True):
            self.unassigned = sorted(self.tasks)
        self._next_id = max(self.tasks, default=0) + 1

    # ---- extra tasks requested from RViz ----------------------------------------------
    def add_task(self, x, y, snap=1.5, weight=1.0, premium=False):
        node, d = self.roads.nearest_node((x, y), kinds=('junction', 'task'))
        if node is None or d > snap:
            return None
        tid = self._next_id
        self._next_id += 1
        self.tasks[tid] = self.roads.pos[node]
        self.task_node[tid] = node
        self.meta[tid] = {'weight': float(weight), 'premium': bool(premium)}
        self.unassigned.append(tid)
        return tid

    # ---- task selection used by the control panel ---------------------------------------------
    def select_tasks(self, normal_lo=1, normal_hi=None, premium=()):
        """Normal tasks numbered normal_lo..normal_hi, plus the premium tasks that were ticked."""
        ids = sorted(self.tasks)
        hi = normal_hi if normal_hi is not None else (ids[-1] if ids else 0)
        normal = [t for t in ids if normal_lo <= t <= hi and not self.meta[t]['premium']]
        prem = [t for t in premium if t in self.tasks and self.meta[t]['premium']]
        return sorted(set(normal) | set(prem))

    def premium_ids(self):
        return sorted(t for t in self.tasks if self.meta[t]['premium'])

    # ---- problem --------------------------------------------------------------------------------
    def problem(self, task_ids, with_dtt=True):
        ids = list(task_ids)
        robots = [{'name': r['name'], 'speed': r.get('speed', self.cfg['control'].get('max_speed', 0.8)),
                   'payload': r.get('payload_kg', 99)} for r in self.robot_cfg]
        prem_robots = [i for i, r in enumerate(self.robot_cfg) if r.get('premium_dedicated')]
        tasks = [{'id': t, 'weight': self.meta[t]['weight'], 'premium': self.meta[t]['premium'],
                  'xy': self.tasks[t]} for t in ids]
        rt = []
        for name in self.robots:
            home = 'home:%s' % name
            row = []
            for t in ids:
                n = self.task_node[t]
                d = self.roads.dist(home, n) + self.roads.dist(n, home)
                row.append(d if math.isfinite(d) else math.inf)
            rt.append(row)
        dtt = None
        if with_dtt:
            nodes = [self.task_node[t] for t in ids]
            dtt = []
            for a in nodes:
                row = []
                for b in nodes:
                    if a == b:
                        row.append(0.0)
                    else:
                        d = self._dtt.get((a, b))
                        if d is None:
                            d = self.roads.dist(a, b)
                            d = d if math.isfinite(d) else 1e3
                            self._dtt[(a, b)] = d
                        row.append(d)
                dtt.append(row)
        return alg.Problem(robots, tasks, rt, dtt, weights=self.ac.get('weights'),
                           dwell=self.dwell, wait=self.wait, premium_robots=prem_robots)

    # ---- one allocation ----------------------------------------------------------------------
    def allocate(self, algorithm=None, task_ids=None, seed=None, reset=True):
        algorithm = algorithm or self.ac.get('default_algorithm', 'svca_wcpga')
        seed = self.ac.get('seed', 7) if seed is None else seed
        ids = list(task_ids if task_ids is not None else self.unassigned)
        if not ids:
            return None
        prob = self.problem(ids, with_dtt=False)
        res = alg.solve(prob, algorithm, self.ac, seed=seed)
        return self._message(prob, res, ids, reset)

    def _message(self, prob, res, ids, reset):
        m = res['metrics']
        self.seq += 1
        if reset:
            self.run_id += 1
            self.assigned = {}
        robots = {}
        for r, name in enumerate(self.robots):
            q = [ids[t] for t in m['queues'][r] if prob.elig[r][t]]
            if q:
                rc = self.robot_cfg[r]
                robots[name] = {'queue': q, 'cost': round(m['times'][r], 1),
                                'kg': round(m['kg'][r], 1), 'util': round(m['util'][r], 2),
                                'premium': sum(1 for t in q if self.meta[t]['premium']),
                                'priority': rc.get('priority', r + 1),
                                'role': 'premium' if rc.get('premium_dedicated') else 'normal'}
                for t in q:
                    self.assigned[t] = name
        done = set(ids)
        self.unassigned = [t for t in self.unassigned if t not in done]
        return {
            'seq': self.seq, 'run_id': self.run_id, 'reset': bool(reset),
            'algorithm': res['algorithm'], 'label': res['label'],
            'selected': sorted(ids),
            'tasks': {str(t): list(self.tasks[t]) for t in ids},
            'task_nodes': {str(t): self.task_node[t] for t in ids},
            'meta': {str(t): self.meta[t] for t in ids},
            'robots': robots,
            'orphans': [ids[t] for t in prob.orphans],
            'makespan': round(m['makespan'], 1), 'total': round(m['total'], 1),
            'premium_mean': round(m['premium_mean'], 1), 'cv': round(m['cv'], 3),
            'score': round(m['score'], 1), 'runtime_s': round(res['runtime_s'], 4),
            'history': [[g, round(f, 1)] for g, f in res['history']],
            'extra': res['extra'], 'n_pending': len(ids)}

    # ---- CLI / service flow: assign everything that is waiting -------------------------------------
    def assign_all(self, status=None):
        if not self.unassigned:
            return None
        return self.allocate(self.ac.get('default_algorithm', 'svca_wcpga'), self.unassigned,
                             reset=False)

    # ---- benchmark: every algorithm on the same task set ------------------------------------------
    def benchmark(self, task_ids, algorithms=None, seed=None, repeats=1):
        """Score each algorithm over `repeats` seeds (seed, seed+1, ...), as the comparison table does.
        score, runtime and imbalance are means over the seeds; makespan, total and premium finish
        are from the first seed."""
        seed = self.ac.get('seed', 7) if seed is None else seed
        ids = list(task_ids)
        prob = self.problem(ids, with_dtt=True)
        rows = []
        for a in (algorithms or alg.BENCH_SET):
            runs = []
            for k in range(repeats):
                t0 = time.perf_counter()
                res = alg.solve(prob, a, self.ac, seed=seed + k)
                runs.append((time.perf_counter() - t0, res))
            first = runs[0][1]
            m = first['metrics']
            rows.append({'algorithm': a, 'label': first['label'],
                         'runtime_ms': round(1000 * sum(t for t, _ in runs) / repeats, 1),
                         'makespan': round(m['makespan'], 1), 'total': round(m['total'], 1),
                         'premium_mean': round(m['premium_mean'], 1),
                         'cv': round(sum(r['metrics']['cv'] for _, r in runs) / repeats, 3),
                         'score': round(sum(r['metrics']['score'] for _, r in runs) / repeats, 1)})
        return {'n_tasks': len(ids), 'seed': seed, 'rows': rows,
                'fastest': min(rows, key=lambda r: r['runtime_ms'])['label'],
                'best_score': min(rows, key=lambda r: r['score'])['label']}
