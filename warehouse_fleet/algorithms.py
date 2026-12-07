"""Task-allocation algorithms (pure python except MAPPO, which uses numpy; no ROS).

Five algorithms, all optimising the same score:

    score = w_makespan*makespan + w_total*total_time/R
          + w_priority*premium_mean_finish + w_workload*cv*makespan

Algorithms:
  'svca_wcpga'    : Shapley value clustering (SVCA) -> WCPGA   (hybrid)
  'de_wcpga'      : differential evolution warm start -> WCPGA
  'optics_nsga2'  : OPTICS clustering -> NSGA-II
  'pso_wcpga'     : PSO warm-start -> WCPGA
  'our_hybrid'    : WCPGA + OPTICS
  'mappo'         : Multi-Agent PPO, shared actor + centralised critic
"""
import copy
import heapq
import math
import random
import time

LABELS = {
    'svca_wcpga':   'SVCA + WCPGA (ours)',
    'optics_nsga2': 'OPTICS + NSGA-II',
    'pso_wcpga':    'PSO + WCPGA',
    'de_wcpga':     'DE + WCPGA',
    'ga_pso':       'GA + PSO',
    'our_hybrid':   'WCPGA + OPTICS',
    'mappo':        'MAPPO',
}
ORDER = ['svca_wcpga', 'optics_nsga2', 'pso_wcpga', 'de_wcpga', 'ga_pso', 'our_hybrid', 'mappo']
# Algorithms compared in the benchmark table, panel and allocator benchmark.
BENCH_SET = ['svca_wcpga', 'optics_nsga2', 'ga_pso', 'our_hybrid', 'mappo']
PEN = 1e5


# -- Problem --------------------------------------------------------------------
class Problem:
    def __init__(self, robots, tasks, rt_dist, dtt=None, weights=None, dwell=2.0, wait=3.0,
                 premium_robots=None):
        self.robots, self.tasks = robots, tasks
        self.R, self.T = len(robots), len(tasks)
        self.w = dict(makespan=1.0, total=0.3, priority=0.5, workload=0.3)
        self.w.update(weights or {})
        self.dtt = dtt
        self.speed   = [float(r['speed'])   for r in robots]
        self.payload = [float(r['payload']) for r in robots]
        self.weight  = [float(t['weight'])  for t in tasks]
        self.prem    = [bool(t['premium'])  for t in tasks]
        self.premium_robots = set(premium_robots) if premium_robots else None
        self.tm = [[(rt_dist[r][t] / self.speed[r] + dwell + wait)
                    if math.isfinite(rt_dist[r][t]) else math.inf
                    for t in range(self.T)] for r in range(self.R)]
        self.elig = [[self.weight[t] <= self.payload[r] + 1e-9
                      and math.isfinite(self.tm[r][t])
                      and (not self.prem[t] or self.premium_robots is None
                           or r in self.premium_robots)
                      for t in range(self.T)] for r in range(self.R)]
        self.elig_list = [[r for r in range(self.R) if self.elig[r][t]] for t in range(self.T)]
        self.orphans = [t for t in range(self.T) if not self.elig_list[t]]
        self.active  = [t for t in range(self.T) if self.elig_list[t]]

    def queues(self, assign):
        per = [[] for _ in range(self.R)]
        for t in self.active:
            per[assign[t]].append(t)
        for r in range(self.R):
            per[r].sort(key=lambda t: (not self.prem[t], self.tm[r][t]))
        return per

    def evaluate(self, assign):
        per = self.queues(assign)
        times, kg, psum, pn, pen = [], [], 0.0, 0, 0.0
        for r, seq in enumerate(per):
            c = k = 0.0
            for t in seq:
                if not self.elig[r][t]:
                    pen += PEN; continue
                c += self.tm[r][t]; k += self.weight[t]
                if self.prem[t]:
                    psum += c; pn += 1
            times.append(c); kg.append(k)
        makespan = max(times) if times else 0.0
        total = sum(times)
        prem_mean = psum / pn if pn else 0.0
        util = [kg[r] / self.payload[r] for r in range(self.R)]
        mu = sum(util) / self.R
        cv = (math.sqrt(sum((u - mu)**2 for u in util) / self.R) / mu) if mu > 0 else 0.0
        w = self.w
        score = (w['makespan']*makespan + w['total']*total/self.R
                 + w['priority']*prem_mean + w['workload']*cv*makespan + pen)
        return {'score': score, 'makespan': makespan, 'total': total,
                'premium_mean': prem_mean, 'cv': cv, 'times': times, 'kg': kg,
                'util': util, 'penalty': pen, 'queues': per}

    def score(self, assign):
        return self.evaluate(assign)['score']

    def objectives(self, assign):
        m = self.evaluate(assign)
        return (m['makespan'] + self.w['total']*m['total']/self.R + m['penalty'],
                m['premium_mean'], m['cv'])

    def repair(self, assign, rng):
        loads = [0.0]*self.R
        for t in self.active:
            r = assign[t]
            if self.elig[r][t]: loads[r] += self.tm[r][t]
        for t in self.active:
            if not self.elig[assign[t]][t]:
                r = min(self.elig_list[t], key=lambda q: loads[q] + self.tm[q][t])
                assign[t] = r; loads[r] += self.tm[r][t]
        return assign

    def random_assign(self, rng):
        a = [0]*self.T
        for t in self.active:
            a[t] = rng.choice(self.elig_list[t])
        return a

    def greedy(self, rng, jitter=0.0):
        order = sorted(self.active,
                       key=lambda t: (len(self.elig_list[t]), not self.prem[t],
                                      -self.weight[t], rng.random()*jitter))
        loads = [0.0]*self.R; a = [0]*self.T
        for t in order:
            r = min(self.elig_list[t], key=lambda q: loads[q]+self.tm[q][t])
            a[t] = r; loads[r] += self.tm[r][t]
        return a


# -- shared local search --------------------------------------------------------
def local_search(prob, assign, rng, passes=3, swaps=250):
    best = prob.score(assign)
    for _ in range(passes):
        improved = False
        tasks = list(prob.active); rng.shuffle(tasks)
        for t in tasks:
            cur = assign[t]
            for r in prob.elig_list[t]:
                if r == cur: continue
                assign[t] = r; s = prob.score(assign)
                if s < best - 1e-9: best, cur, improved = s, r, True
                else: assign[t] = cur
            assign[t] = cur
        for _ in range(swaps):
            if len(prob.active) < 2: break
            a, b = rng.sample(prob.active, 2)
            ra, rb = assign[a], assign[b]
            if ra == rb or not (prob.elig[rb][a] and prob.elig[ra][b]): continue
            assign[a], assign[b] = rb, ra; s = prob.score(assign)
            if s < best - 1e-9: best, improved = s, True
            else: assign[a], assign[b] = ra, rb
        if not improved: break
    return assign


# -- shared GA engine -----------------------------------------------------------
def _ga_engine(prob, p, rng, seeds, directed, genes=None, expand=None):
    n = genes if genes is not None else prob.T
    expand = expand or (lambda g: g)

    def fit(g): return prob.score(expand(g))
    def rand_gene(i):
        return rng.randrange(prob.R) if genes is not None else (
            rng.choice(prob.elig_list[i]) if prob.elig_list[i] else 0)

    pop = [list(s) for s in seeds][:p['population']]
    while len(pop) < p['population']:
        pop.append([rand_gene(i) for i in range(n)])
    scored = sorted(((fit(g), g) for g in pop), key=lambda s: s[0])
    history = [(0, scored[0][0])]
    for gen in range(1, p['generations']+1):
        nxt = [(f, g[:]) for f, g in scored[:p['elitism']]]
        while len(nxt) < p['population']:
            pa = min(rng.sample(scored, min(p['tournament'], len(scored))), key=lambda s: s[0])[1]
            pb = min(rng.sample(scored, min(p['tournament'], len(scored))), key=lambda s: s[0])[1]
            child = [pa[i] if rng.random() < 0.5 else pb[i] for i in range(n)] \
                if rng.random() < p['crossover_rate'] else pa[:]
            if rng.random() < p['mutation_rate'] and n:
                m = rng.random()
                if directed and m < 0.4 and genes is None:
                    m_ = prob.evaluate(child)
                    busy = max(range(prob.R), key=lambda r: m_['times'][r])
                    mine = [t for t in prob.active if child[t]==busy and len(prob.elig_list[t])>1]
                    if mine:
                        t = rng.choice(mine)
                        child[t] = rng.choice([r for r in prob.elig_list[t] if r!=busy])
                elif m < 0.7:
                    i = rng.randrange(n); child[i] = rand_gene(i)
                elif n > 1:
                    i, j = rng.sample(range(n), 2); child[i], child[j] = child[j], child[i]
            nxt.append((fit(child), child))
        scored = sorted(nxt, key=lambda s: s[0])
        if gen % 10 == 0 or gen == p['generations']:
            history.append((gen, scored[0][0]))
    return scored[0][1], history


# -- SVCA helpers: Shapley value clustering (Varghese et al., IEEE Access 2026, Sec. V.B)
def _svca_scores(prob):
    """Normalised terms of the cooperative game.

    tmn[r][t]  : robot r's time for task t, scaled to [0, 1] (1 = unreachable)
    c_r        : robot contribution = half speed share + half payload share
    q_t        : task requirement = priority (premium 1.0, normal 0.5) plus
                 ease (1 - mean normalised time), so less demanding tasks score higher
    """
    R, T = prob.R, prob.T
    finite = [prob.tm[r][t] for r in range(R) for t in prob.active
              if math.isfinite(prob.tm[r][t])]
    tmax = max(finite) if finite else 1.0
    tmn = [[min(1.0, prob.tm[r][t] / tmax) if math.isfinite(prob.tm[r][t]) else 1.0
            for t in range(T)] for r in range(R)]
    smax, pmax = max(prob.speed), max(prob.payload)
    c_r = [0.5 * prob.speed[r] / smax + 0.5 * prob.payload[r] / pmax for r in range(R)]
    q_t = [0.0] * T
    for t in prob.active:
        mean_time = sum(tmn[r][t] for r in range(R)) / R
        q_t[t] = (1.0 if prob.prem[t] else 0.5) + (1.0 - mean_time)
    return tmn, c_r, q_t


def _coalition_value(rs, ts, sum_c, sum_q, pair_sum, share, lam, mu, cap, zeta):
    """Characteristic function v(S) of a coalition with rs robots and ts tasks.

    v = sum of robot contributions + sum of task requirements
        - lam * average robot-task distance            (distance penalty)
        - mu * overuse * rs                            (usage penalty: tasks per robot above fair share)
        - zeta * max(0, size - cap)                    (coalition size limit, for computational efficiency)
    A coalition with tasks but no robot is infeasible and scores -ts.
    """
    if rs == 0:
        return -float(ts)
    size_pen = zeta * max(0, rs + ts - cap)
    if ts == 0:
        return sum_c - size_pen
    avg = pair_sum / (rs * ts)
    overuse = max(0.0, ts / rs - share)
    return sum_c + sum_q - lam * avg - mu * overuse * rs - size_pen


def _coalition_cap(prob):
    """Largest coalition size (robots + tasks) that is still cheap to evaluate:
    one robot's share of the players plus one extra."""
    return math.ceil((prob.R + len(prob.active)) / prob.R) + 1


def _shapley(prob, rng, samples, lam, mu, zeta):
    """Monte Carlo Shapley values: average marginal contribution over random orderings."""
    tmn, c_r, q_t = _svca_scores(prob)
    R = prob.R
    players = list(range(R)) + [R + t for t in prob.active]
    share = max(len(prob.active), 1) / R
    cap = _coalition_cap(prob)
    phi = {p: 0.0 for p in players}
    for _ in range(samples):
        order = players[:]
        rng.shuffle(order)
        rs_list, ts_list = [], []
        sc = sq = ps = 0.0
        prev = 0.0
        for p in order:
            if p < R:
                ps += sum(tmn[p][t] for t in ts_list)
                sc += c_r[p]
                rs_list.append(p)
            else:
                t = p - R
                ps += sum(tmn[r][t] for r in rs_list)
                sq += q_t[t]
                ts_list.append(t)
            v = _coalition_value(len(rs_list), len(ts_list), sc, sq, ps, share, lam, mu, cap, zeta)
            phi[p] += v - prev
            prev = v
    n = float(samples)
    return ({r: phi[r] / n for r in range(R)},
            {t: phi[R + t] / n for t in prob.active})


def _assign_within(prob, clusters):
    """Give each task in a cluster to the cluster's robot that finishes it soonest."""
    assign = [0] * prob.T
    load = [0.0] * prob.R
    for c in clusters:
        for t in sorted(c['tasks'], key=lambda t: prob.tm[c['robots'][0]][t]):
            pool = [r for r in c['robots'] if prob.elig[r][t]] or prob.elig_list[t]
            r = min(pool, key=lambda q: load[q] + prob.tm[q][t])
            assign[t] = r
            load[r] += prob.tm[r][t]
    return assign


def _svca_candidates(prob, phi_r, phi_t, lam, mu, zeta):
    """Pairing and merging for every robot-cluster count Nc = |R| .. 1.

    Pairing: each pass, robots in decreasing Shapley value each take the lowest-valued
    remaining task they can serve.  Merging: when Nc is below the current cluster count,
    the two clusters with the lowest summed robot Shapley values are combined.
    Each candidate is scored with V(Cs) = sum over clusters of the coalition value.
    """
    R = prob.R
    tmn, c_r, q_t = _svca_scores(prob)
    share = max(len(prob.active), 1) / R
    cap = _coalition_cap(prob)
    order_r = sorted(range(R), key=lambda r: -phi_r[r])
    clusters = [{'robots': [r], 'tasks': []} for r in order_r]
    rem = sorted(prob.active, key=lambda t: phi_t[t])
    while rem:
        took = False
        for c in clusters:
            r = c['robots'][0]
            for t in rem:
                if prob.elig[r][t]:
                    c['tasks'].append(t)
                    rem.remove(t)
                    took = True
                    break
        if not took:
            break
    cands = []
    cur = [{'robots': list(c['robots']), 'tasks': list(c['tasks'])} for c in clusters]
    for nc in range(R, 0, -1):
        while len(cur) > nc:
            cur.sort(key=lambda c: sum(phi_r[r] for r in c['robots']))
            a, b = cur[0], cur[1]
            merged = {'robots': a['robots'] + b['robots'], 'tasks': a['tasks'] + b['tasks']}
            cur = [merged] + cur[2:]
        V = 0.0
        for c in cur:
            rs, ts = len(c['robots']), len(c['tasks'])
            V += _coalition_value(rs, ts,
                                  sum(c_r[r] for r in c['robots']),
                                  sum(q_t[t] for t in c['tasks']),
                                  sum(tmn[r][t] for r in c['robots'] for t in c['tasks']),
                                  share, lam, mu, cap, zeta)
        cands.append((nc, V, _assign_within(prob, cur),
                      [{'robots': list(c['robots']), 'tasks': list(c['tasks'])} for c in cur]))
    return cands


# -- OPTICS helpers ------------------------------------------------------------
def optics(D, min_samples=3, max_eps=math.inf):
    n = len(D); core = []
    for i in range(n):
        ds = sorted(D[i])
        c = ds[min_samples-1] if len(ds) >= min_samples else math.inf
        core.append(c if c <= max_eps else math.inf)
    reach, done, order = [math.inf]*n, [False]*n, []
    for s in range(n):
        if done[s]: continue
        done[s] = True; order.append(s)
        if core[s] == math.inf: continue
        seeds = []
        def update(pnt):
            for o in range(n):
                if done[o] or D[pnt][o] > max_eps: continue
                nr = max(core[pnt], D[pnt][o])
                if nr < reach[o]: reach[o] = nr; heapq.heappush(seeds,(nr,o))
        update(s)
        while seeds:
            r_, o = heapq.heappop(seeds)
            if done[o] or r_ > reach[o]: continue
            done[o] = True; order.append(o)
            if core[o] != math.inf: update(o)
    return order, reach, core


def optics_clusters(order, reach, core, eps):
    lab, cur = [-1]*len(order), -1
    for p in order:
        if reach[p] > eps:
            if core[p] <= eps: cur += 1; lab[p] = cur
            else: lab[p] = -1
        else: lab[p] = cur
    return lab


def make_groups(prob, p):
    n = prob.T; D = prob.dtt
    if D is None:
        pts = [t['xy'] for t in prob.tasks]
        D = [[math.dist(a, b) for b in pts] for a in pts]
    order, reach, core = optics(D, p['min_samples'], p['max_eps'])
    lab = optics_clusters(order, reach, core, p['cluster_eps'])
    if max(lab) < 0: return [[t] for t in range(n)], {'clusters': 0, 'noise': n}
    noise = [i for i in range(n) if lab[i] < 0]
    for i in noise:
        near = min((j for j in range(n) if lab[j] >= 0), key=lambda j: D[i][j])
        lab[i] = lab[near]
    pos = {t: k for k, t in enumerate(order)}
    groups = []
    for c in range(max(lab)+1):
        mem = sorted((i for i in range(n) if lab[i]==c), key=lambda i: pos[i])
        for k in range(0, len(mem), p['max_group']): groups.append(mem[k:k+p['max_group']])
    return groups, {'clusters': max(lab)+1, 'noise': len(noise), 'groups': len(groups)}


# -- NSGA-II helpers -----------------------------------------------------------
def _dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

def _fronts(objs):
    n = len(objs); dom, cnt, fronts = [[] for _ in range(n)], [0]*n, [[]]
    for i in range(n):
        for j in range(n):
            if i == j: continue
            if _dominates(objs[i], objs[j]): dom[i].append(j)
            elif _dominates(objs[j], objs[i]): cnt[i] += 1
        if cnt[i] == 0: fronts[0].append(i)
    k = 0
    while fronts[k]:
        nxt = []
        for i in fronts[k]:
            for j in dom[i]:
                cnt[j] -= 1
                if cnt[j] == 0: nxt.append(j)
        k += 1; fronts.append(nxt)
    return fronts[:-1]

def _crowding(objs, front):
    d = {i: 0.0 for i in front}
    for m in range(len(objs[0])):
        s = sorted(front, key=lambda i: objs[i][m])
        d[s[0]] = d[s[-1]] = math.inf
        span = objs[s[-1]][m] - objs[s[0]][m] or 1.0
        for a in range(1, len(s)-1):
            d[s[a]] += (objs[s[a+1]][m] - objs[s[a-1]][m]) / span
    return d


# ==============================================================================
#  ALGORITHM 1  SVCA + WCPGA  (hybrid)
#  SVCA (Shapley value clustering) assigns each robot and task a Shapley value
#  from a cooperative game, pairs tasks with robots, merges clusters, and keeps the
#  clustering with the highest coalition value.  Those allocations seed WCPGA, which
#  evolves a full assignment with workload-directed mutation and local-search polish.
# ==============================================================================
def run_svca_wcpga(prob, cfg, rng):
    p_s = _params(cfg.get('svca'), dict(samples=200, lam=1.0, mu=0.5, zeta=0.5))
    p_w = _params(cfg.get('wcpga'), dict(population=80, generations=150,
                                         crossover_rate=0.9, mutation_rate=0.25,
                                         elitism=2, tournament=3, local_search=True))
    phi_r, phi_t = _shapley(prob, rng, p_s['samples'], p_s['lam'], p_s['mu'], p_s['zeta'])
    cands = _svca_candidates(prob, phi_r, phi_t, p_s['lam'], p_s['mu'], p_s['zeta'])
    nc, value, _, _ = max(cands, key=lambda c: c[1])
    seeds = [prob.repair(list(a), rng) for _, _, a, _ in cands]
    for j in range(p_w['population'] // 4):
        seeds.append(prob.greedy(rng, jitter=0.4 + 0.1 * j))
    best, hist = _ga_engine(prob, p_w, rng, seeds, directed=True)
    best = prob.repair(list(best), rng)
    if p_w.get('local_search', True):
        best = local_search(prob, best, rng)
        hist.append((p_w['generations'] + 1, prob.score(best)))
    return best, hist, {'svca_clusters': nc, 'svca_value': round(value, 3),
                        'shapley_samples': p_s['samples']}


# ==============================================================================
#  ALGORITHM 2  OPTICS + NSGA-II  (comparison 2)
#  OPTICS groups tasks by road-distance density (no forced cluster count).
#  NSGA-II assigns groups to robots optimising three objectives simultaneously:
#  makespan+total, premium finish, and load balance (cv).
# ==============================================================================
def run_optics_nsga2(prob, cfg, rng):
    po = _params(cfg.get('optics'), dict(min_samples=3, max_eps=8.0, cluster_eps=2.6, max_group=9))
    pn = _params(cfg.get('nsga2'),  dict(population=60, generations=100,
                                         crossover_rate=0.9, mutation_rate=0.25))
    groups, info = make_groups(prob, po); G = len(groups)

    def expand(g):
        a = [0]*prob.T
        for gi, members in enumerate(groups):
            for t in members: a[t] = g[gi]
        return prob.repair(a, rng)

    def objs(g):
        m = prob.evaluate(expand(g))
        return (m['makespan']+0.3*m['total']/prob.R+m['penalty'], m['premium_mean'], m['cv'])

    N = pn['population']
    pop = [prob.random_assign(rng) for _ in range(N//2)] + \
          [[rng.randrange(prob.R) for _ in range(G)] for _ in range(N//2)]
    oa = [objs(g) for g in pop]; hist = []
    for gen in range(1, pn['generations']+1):
        fr = _fronts(oa); rank = {i: k for k, f in enumerate(fr) for i in f}
        crowd = {}
        for f in fr: crowd.update(_crowding(oa, f))
        def pick():
            a_, b_ = rng.sample(range(len(pop)), 2)
            return pop[a_] if (rank[a_], -crowd.get(a_,0)) < (rank[b_], -crowd.get(b_,0)) else pop[b_]
        kids = []
        while len(kids) < N:
            pa, pb = pick(), pick()
            c = [pa[i] if rng.random() < 0.5 else pb[i] for i in range(G)] \
                if rng.random() < pn['crossover_rate'] else pa[:]
            if rng.random() < pn['mutation_rate'] and G:
                c[rng.randrange(G)] = rng.randrange(prob.R)
            kids.append(c)
        allp = pop+kids; allo = oa+[objs(k) for k in kids]
        fr2 = _fronts(allo); newp, newo = [], []
        for f in fr2:
            if len(newp)+len(f) <= N:
                for i in f: newp.append(allp[i]); newo.append(allo[i])
            else:
                cd = _crowding(allo, f)
                for i in sorted(f, key=lambda i: -cd[i])[:N-len(newp)]:
                    newp.append(allp[i]); newo.append(allo[i])
                break
        pop, oa = newp, newo
        if gen % 10 == 0:
            hist.append((gen, prob.score(expand(min(pop, key=lambda g: prob.score(expand(g)))))))
    best = min(pop, key=lambda g: prob.score(expand(g)))
    a = expand(best); a = local_search(prob, a, rng)
    hist.append((pn['generations']+1, prob.score(a))); info['genes'] = G
    return a, hist, info


# ==============================================================================
#  ALGORITHM 3  PSO + WCPGA  (comparison 3)
#  PSO quickly explores the assignment space with continuous relaxation.
#  Its best particle seeds WCPGA, which refines with directed mutation and
#  task-swap local search.
# ==============================================================================
def run_pso_wcpga(prob, cfg, rng):
    pp = _params(cfg.get('pso'),    dict(particles=40, iterations=80, w=0.7, c1=1.5, c2=1.5))
    pw = _params(cfg.get('wcpga'),  dict(population=60, generations=100, crossover_rate=0.9,
                                         mutation_rate=0.25, elitism=2, tournament=3, local_search=True))
    R, T = prob.R, prob.T; vmax = max(1.0, R/3.0)

    def decode(x):
        a = [0]*T
        for t in prob.active:
            r = min(R-1, max(0, int(x[t])))
            if not prob.elig[r][t]:
                r = min(prob.elig_list[t], key=lambda q: abs(q+0.5-x[t]))
            a[t] = r
        return a

    X, V, pbest, pfit = [], [], [], []
    for k in range(pp['particles']):
        g = prob.greedy(rng, jitter=0.4*k) if k < 4 else prob.random_assign(rng)
        x = [g[t]+rng.random()*0.98 for t in range(T)]
        X.append(x); V.append([(rng.random()-0.5) for _ in range(T)])
        pbest.append(x[:]); pfit.append(prob.score(decode(x)))
    gi = min(range(len(X)), key=lambda i: pfit[i])
    gbest, gfit = pbest[gi][:], pfit[gi]; hist = [(0, gfit)]
    for it in range(1, pp['iterations']+1):
        for k in range(pp['particles']):
            x, v, pb = X[k], V[k], pbest[k]
            for t in prob.active:
                v[t] = (pp['w']*v[t] + pp['c1']*rng.random()*(pb[t]-x[t])
                        + pp['c2']*rng.random()*(gbest[t]-x[t]))
                v[t] = max(-vmax, min(vmax, v[t]))
                x[t] = min(R-1e-6, max(0.0, x[t]+v[t]))
            f = prob.score(decode(x))
            if f < pfit[k]: pfit[k], pbest[k] = f, x[:]
            if f < gfit: gfit, gbest = f, x[:]
        if it % 10 == 0: hist.append((it, gfit))
    # WCPGA stage: warm-start from PSO best particle
    seeds = [prob.repair(decode(gbest), rng)] + \
            [prob.greedy(rng, jitter=0.3*j) for j in range(pw['population']//4)]
    best, hist2 = _ga_engine(prob, pw, rng, seeds, directed=True)
    best = prob.repair(list(best), rng)
    if pw.get('local_search', True):
        best = local_search(prob, best, rng)
        hist2.append((pw['generations']+1, prob.score(best)))
    return best, hist+hist2, {'pso_iters': pp['iterations']}


# ==============================================================================
#  ALGORITHM 4  WCPGA + OPTICS
#  OPTICS clusters tasks by road distance (density-aware, no fixed k).
#  WCPGA assigns clusters with workload-priority seeding and directed mutation,
#  then a task-level local search refines the final assignment.
#  Fastest of the six in the 7-seed benchmark; its score is about 2 % above the best.
# ==============================================================================
def run_our_hybrid(prob, cfg, rng):
    po = _params(cfg.get('optics'), dict(min_samples=3, max_eps=8.0, cluster_eps=2.6, max_group=9))
    ph = _params(cfg.get('our_hybrid'), dict(population=40, generations=60))
    p  = dict(_params(cfg.get('wcpga'), dict(crossover_rate=0.9, mutation_rate=0.25,
                                             elitism=2, tournament=3)), **ph)
    groups, info = make_groups(prob, po); G = len(groups)

    def expand(g):
        a = [0]*prob.T
        for gi, members in enumerate(groups):
            for t in members: a[t] = g[gi]
        return prob.repair(a, rng)

    seeds = []
    for j in range(6):
        loads = [0.0]*prob.R; order = list(range(G))
        rng.shuffle(order) if j else order.sort(key=lambda gi: -len(groups[gi]))
        g_ = [0]*G
        for gi in order:
            def cost(r, gi=gi):
                return loads[r]+sum(prob.tm[r][t] if prob.elig[r][t] else 1e4 for t in groups[gi])
            r = min(range(prob.R), key=cost); g_[gi] = r; loads[r] += cost(r)-loads[r]
        seeds.append(g_)
    best, hist = _ga_engine(prob, p, rng, seeds, directed=False, genes=G, expand=expand)
    a = expand(best); a = local_search(prob, a, rng)
    hist.append((p['generations']+1, prob.score(a))); info['genes'] = G
    return a, hist, info



# ==============================================================================
#  ALGORITHM 6  MAPPO  (Multi-Agent Proximal Policy Optimization)
#  Each robot is an agent with a shared actor. In every round each robot samples
#  one unclaimed task it is allowed to take, from features of its own state (road
#  time, load, premium/payload match, unclaimed share). If several robots pick the
#  same task the one with the shortest time keeps it. A centralised critic sees the
#  global state (all loads, what is still unclaimed) and estimates the team return.
#  Training uses PPO's clipped objective with the centralised value as baseline.
#  Actor = linear softmax policy, critic = linear value, hand-written numpy gradients
#  and Adam (no deep-learning framework needed). Trained on the instance being
#  allocated, as the GA variants are; the best sampled or greedy allocation is kept.
# ==============================================================================
def run_mappo(prob, cfg, rng):
    try:
        import numpy as np
    except ImportError as e:
        raise RuntimeError('MAPPO needs numpy (pip install numpy)') from e
    pm = _params(cfg.get('mappo'), dict(iterations=30, episodes=8, epochs=4, lr=0.05,
                                        clip=0.2, c_ent=0.01, c_val=0.5))
    R, T = prob.R, prob.T
    nrng = np.random.default_rng(rng.randrange(2 ** 31))
    tm = np.array([[prob.tm[r][t] if math.isfinite(prob.tm[r][t]) else 0.0
                    for t in range(T)] for r in range(R)])
    elig = np.array(prob.elig, dtype=bool)
    act = np.zeros(T, dtype=bool)
    act[prob.active] = True
    prem = np.array(prob.prem, dtype=float)
    weight = np.array(prob.weight, dtype=float)
    payload = np.array(prob.payload, dtype=float)
    premrob = np.array([0.0 if (prob.premium_robots is not None and r not in prob.premium_robots)
                        else 1.0 for r in range(R)])
    n_act = max(int(act.sum()), 1)
    n_prem = max(float((prem * act).sum()), 1.0)
    tmax = max(float(tm[elig].max()), 1e-9)
    Ls = max(float(tm[elig].sum()) / R, 1e-9)
    F, GD = 8, 6

    def phi(loads, claimed):
        """Per-agent, per-task features, shape (R, T, F)."""
        P = np.empty((R, T, F))
        P[:, :, 0] = tm / tmax
        P[:, :, 1] = (loads[:, None] + tm) / Ls
        P[:, :, 2] = prem[None, :] * premrob[:, None]
        P[:, :, 3] = prem[None, :]
        P[:, :, 4] = weight[None, :] / payload[:, None]
        P[:, :, 5] = ((loads - loads.mean()) / Ls)[:, None]
        P[:, :, 6] = (~claimed).sum() / n_act
        P[:, :, 7] = 1.0
        return P

    def gfeat(loads, claimed):
        """Centralised critic input: global state, shape (GD,)."""
        unc = ~claimed
        return np.array([loads.mean() / Ls, loads.max() / Ls, loads.std() / Ls,
                         unc.sum() / n_act, (unc & (prem > 0)).sum() / n_prem, 1.0])

    def rollout(w, v, sample):
        loads = np.zeros(R)
        claimed = ~act
        assign = [0] * T
        steps = []
        while (~claimed).any():
            valid = elig & (~claimed)[None, :]
            P = phi(loads, claimed)
            logits = np.where(valid, P @ w, -1e9)
            mx = logits.max(axis=1, keepdims=True)
            ex = np.where(valid, np.exp(logits - mx), 0.0)
            pi = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-300)
            chosen = -np.ones(R, dtype=int)
            for r in range(R):
                if valid[r].any():
                    chosen[r] = int(nrng.choice(T, p=pi[r])) if sample else int(np.argmax(pi[r]))
            has = np.where(chosen >= 0)[0]
            logp = np.zeros(R)
            logp[has] = np.log(pi[has, chosen[has]] + 1e-12)
            steps.append((P, valid, chosen, logp, gfeat(loads, claimed)))
            winner = {}
            for r in range(R):
                t = chosen[r]
                if t >= 0 and (t not in winner or tm[r, t] < tm[winner[t], t]):
                    winner[t] = r
            for t, r in winner.items():
                assign[t] = r
                loads[r] += tm[r, t]
                claimed[t] = True
        return steps, prob.score(assign), assign

    def adam(p_, g, m, s, step, lr, b1=0.9, b2=0.999):
        m *= b1; m += (1 - b1) * g
        s *= b2; s += (1 - b2) * g * g
        p_ -= lr * (m / (1 - b1 ** step)) / (np.sqrt(s / (1 - b2 ** step)) + 1e-8)

    w = nrng.normal(0.0, 0.1, F)
    v = np.zeros(GD)
    mw, sw, mv, sv = np.zeros(F), np.zeros(F), np.zeros(GD), np.zeros(GD)
    ref = max(prob.score(prob.greedy(rng)), 1e-9)
    best_s, best_a, hist, step, episodes = math.inf, None, [], 0, 0

    for it in range(1, pm['iterations'] + 1):
        batch = []
        for _ in range(pm['episodes']):
            steps, s, a = rollout(w, v, True)
            episodes += 1
            if s < best_s:
                best_s, best_a = s, a
            batch.append((steps, -s / ref))
        _, s, a = rollout(w, v, False)
        if s < best_s:
            best_s, best_a = s, a
        hist.append((it, best_s))

        rows = [(st, ret) for steps, ret in batch for st in steps]
        P_all = np.stack([st[0] for st, _ in rows])
        valid_all = np.stack([st[1] for st, _ in rows])
        chosen_all = np.stack([st[2] for st, _ in rows])
        logp_all = np.stack([st[3] for st, _ in rows])
        G_all = np.stack([st[4] for st, _ in rows])
        ret_all = np.array([ret for _, ret in rows])
        N = len(rows)
        mask = (chosen_all >= 0).astype(float)
        ci = np.maximum(chosen_all, 0)
        A = ret_all - G_all @ v
        A = (A - A.mean()) / (A.std() + 1e-8)
        cnt = max(mask.sum(), 1.0)

        for _ in range(pm['epochs']):
            logits = np.where(valid_all, np.einsum('nrtf,f->nrt', P_all, w), -1e9)
            mx = logits.max(axis=-1, keepdims=True)
            ex = np.where(valid_all, np.exp(logits - mx), 0.0)
            Z = np.maximum(ex.sum(axis=-1, keepdims=True), 1e-300)
            pi = ex / Z
            logpi = np.where(valid_all, logits - mx - np.log(Z), 0.0)
            lp_new = np.take_along_axis(logpi, ci[..., None], axis=-1)[..., 0]
            ratio = np.exp(lp_new - logp_all)
            Ab = np.broadcast_to(A[:, None], ratio.shape)
            inside = np.where(Ab >= 0, ratio < 1 + pm['clip'], ratio > 1 - pm['clip'])
            coef = -Ab * ratio * inside * mask
            mean = np.einsum('nrt,nrtf->nrf', pi, P_all)
            idx = np.broadcast_to(ci[:, :, None, None], (N, R, 1, F))
            chosen_phi = np.take_along_axis(P_all, idx, axis=2)[:, :, 0, :]
            g_pol = np.einsum('nr,nrf->f', coef, chosen_phi - mean) / cnt
            gH = -np.einsum('nrt,nrtf,nrt->nrf', pi, P_all - mean[:, :, None, :], logpi)
            g_ent = -pm['c_ent'] * np.einsum('nr,nrf->f', mask, gH) / cnt
            gv = pm['c_val'] * 2.0 * (G_all * (G_all @ v - ret_all)[:, None]).mean(axis=0)
            step += 1
            adam(w, g_pol + g_ent, mw, sw, step, pm['lr'])
            adam(v, gv, mv, sv, step, pm['lr'])

    best = local_search(prob, list(best_a), rng)
    hist.append((pm['iterations'] + 1, prob.score(best)))
    return best, hist, {'iterations': pm['iterations'], 'episodes': episodes,
                        'ref_score': round(ref, 1)}



# ==============================================================================
#  SUB-PROBLEMS  (used by the decomposition hybrid and by failure recovery)
# ==============================================================================
def _sub_problem(prob, robot_idx, task_idx):
    """Problem restricted to some robots and tasks.  Copies the exact time and
    eligibility data of those robots and tasks, so sub-solutions lift back exactly."""
    sub = copy.copy(prob)
    sub.robots = [prob.robots[r] for r in robot_idx]
    sub.tasks = [prob.tasks[t] for t in task_idx]
    sub.R, sub.T = len(robot_idx), len(task_idx)
    sub.w = dict(prob.w)
    sub.speed = [prob.speed[r] for r in robot_idx]
    sub.payload = [prob.payload[r] for r in robot_idx]
    sub.weight = [prob.weight[t] for t in task_idx]
    sub.prem = [prob.prem[t] for t in task_idx]
    sub.premium_robots = (None if prob.premium_robots is None else
                          {j for j, r in enumerate(robot_idx) if r in prob.premium_robots})
    sub.tm = [[prob.tm[r][t] for t in task_idx] for r in robot_idx]
    sub.elig = [[prob.elig[r][t] for t in task_idx] for r in robot_idx]
    sub.elig_list = [[j for j in range(sub.R) if sub.elig[j][i]] for i in range(sub.T)]
    sub.orphans = [i for i in range(sub.T) if not sub.elig_list[i]]
    sub.active = [i for i in range(sub.T) if sub.elig_list[i]]
    sub.dtt = None
    return sub


def _lift(assign_sub, robot_idx, task_idx, base):
    """Map a sub-problem assignment back to global robot and task indices."""
    out = list(base)
    for i, t in enumerate(task_idx):
        out[t] = robot_idx[assign_sub[i]]
    return out


# ==============================================================================
#  Warm-start candidates similar to PSO + WCPGA: same WCPGA stage, different first stage
# ==============================================================================
def _keys_decode(prob, x):
    R, T = prob.R, prob.T
    a = [0] * T
    for t in prob.active:
        r = min(R - 1, max(0, int(x[t])))
        if not prob.elig[r][t]:
            r = min(prob.elig_list[t], key=lambda q: abs(q + 0.5 - x[t]))
        a[t] = r
    return a


def _keys_init(prob, rng, n):
    X = []
    for k in range(n):
        g = prob.greedy(rng, jitter=0.4 * k) if k < 4 else prob.random_assign(rng)
        X.append([g[t] + rng.random() * 0.98 for t in range(prob.T)])
    return X


def _wcpga_stage(prob, pw, rng, warm, hist):
    seeds = [prob.repair(list(warm), rng)] + \
            [prob.greedy(rng, jitter=0.3 * j) for j in range(pw['population'] // 4)]
    best, hist2 = _ga_engine(prob, pw, rng, seeds, directed=True)
    best = prob.repair(list(best), rng)
    if pw.get('local_search', True):
        best = local_search(prob, best, rng)
        hist2.append((pw['generations'] + 1, prob.score(best)))
    return best, hist + hist2


_WCPGA_DEFAULT = dict(population=60, generations=100, crossover_rate=0.9, mutation_rate=0.25,
                      elitism=2, tournament=3, local_search=True)


def run_de_wcpga(prob, cfg, rng):
    """Differential evolution (DE/rand/1/bin) on continuous keys, then WCPGA."""
    pd = _params(cfg.get('de'), dict(population=40, generations=80, F=0.6, CR=0.9))
    pw = _params(cfg.get('wcpga'), _WCPGA_DEFAULT)
    X = _keys_init(prob, rng, pd['population'])
    fit = [prob.score(_keys_decode(prob, x)) for x in X]
    hist = [(0, min(fit))]
    n = pd['population']
    for gen in range(1, pd['generations'] + 1):
        for i in range(n):
            a, b, c = rng.sample([j for j in range(n) if j != i], 3)
            jrand = rng.choice(prob.active)
            trial = X[i][:]
            for t in prob.active:
                if t == jrand or rng.random() < pd['CR']:
                    trial[t] = min(prob.R - 1e-6, max(0.0, X[a][t] + pd['F'] * (X[b][t] - X[c][t])))
            f = prob.score(_keys_decode(prob, trial))
            if f <= fit[i]:
                X[i], fit[i] = trial, f
        if gen % 10 == 0:
            hist.append((gen, min(fit)))
    gi = min(range(n), key=lambda i: fit[i])
    return _wcpga_stage(prob, pw, rng, _keys_decode(prob, X[gi]), hist) + ({'warm_iters': pd['generations']},)


# ==============================================================================
#  GA + PSO: GA searches assignments, PSO refines continuous keys seeded by the GA best
# ==============================================================================
def run_ga_pso(prob, cfg, rng):
    pg = _params(cfg.get('ga'), dict(population=40, generations=80, crossover_rate=0.9,
                                     mutation_rate=0.25, elitism=2, tournament=3))
    pp = _params(cfg.get('pso_stage'), dict(particles=40, iterations=80, w=0.7, c1=1.5, c2=1.5))
    R, T = prob.R, prob.T
    vmax = max(1.0, R / 3.0)
    seeds = [prob.greedy(rng, jitter=0.4 * j) for j in range(pg['population'] // 4)]
    ga_best, hist = _ga_engine(prob, pg, rng, seeds, directed=True)
    ga_best = list(ga_best)
    hist = [(g, f) for g, f in hist]
    X = [[ga_best[t] + rng.random() * 0.98 for t in range(T)]]
    X += _keys_init(prob, rng, pp['particles'] - 1)
    V = [[(rng.random() - 0.5) for _ in range(T)] for _ in X]
    pbest = [x[:] for x in X]
    pfit = [prob.score(_keys_decode(prob, x)) for x in X]
    gi = min(range(len(X)), key=lambda i: pfit[i])
    gbest, gfit = pbest[gi][:], pfit[gi]
    hist.append((pg['generations'] + 1, gfit))
    for it in range(1, pp['iterations'] + 1):
        for k in range(len(X)):
            x, v, pb = X[k], V[k], pbest[k]
            for t in prob.active:
                v[t] = (pp['w'] * v[t] + pp['c1'] * rng.random() * (pb[t] - x[t])
                        + pp['c2'] * rng.random() * (gbest[t] - x[t]))
                v[t] = max(-vmax, min(vmax, v[t]))
                x[t] = min(R - 1e-6, max(0.0, x[t] + v[t]))
            f = prob.score(_keys_decode(prob, x))
            if f < pfit[k]:
                pfit[k], pbest[k] = f, x[:]
            if f < gfit:
                gfit, gbest = f, x[:]
        if it % 10 == 0:
            hist.append((pg['generations'] + 1 + it, gfit))
    best = prob.repair(_keys_decode(prob, gbest), rng)
    best = local_search(prob, best, rng)
    hist.append((pg['generations'] + pp['iterations'] + 2, prob.score(best)))
    return best, hist, {'ga_generations': pg['generations'], 'pso_iterations': pp['iterations']}


# -- dispatcher ----------------------------------------------------------------
RUNNERS = {
    'svca_wcpga':   run_svca_wcpga,
    'optics_nsga2': run_optics_nsga2,
    'pso_wcpga':    run_pso_wcpga,
    'de_wcpga':     run_de_wcpga,
    'ga_pso':       run_ga_pso,
    'our_hybrid':   run_our_hybrid,
    'mappo':        run_mappo,
}

def _params(given, default):
    out = dict(default); out.update(given or {}); return out


def solve(prob, algorithm, cfg=None, seed=7):
    cfg = cfg or {}
    if algorithm not in RUNNERS:
        raise ValueError('unknown algorithm %r (choose from %s)' % (algorithm, ', '.join(ORDER)))
    rng = random.Random(seed)
    t0 = time.perf_counter()
    if not prob.active:
        assign, hist, extra = [0]*prob.T, [], {}
    else:
        assign, hist, extra = RUNNERS[algorithm](prob, cfg, rng)
    dt = time.perf_counter() - t0
    return {'algorithm': algorithm, 'label': LABELS[algorithm], 'assign': assign,
            'metrics': prob.evaluate(assign), 'runtime_s': dt, 'history': hist, 'extra': extra}
