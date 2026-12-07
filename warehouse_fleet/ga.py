"""Genetic algorithm for multi-robot task allocation + sequencing (pure python).

Chromosome  = (assign, order)
  assign[t] : robot index that performs task t           (uniform crossover)
  order     : permutation of all tasks; a robot visits its tasks in the
              relative order they appear here              (order crossover OX)
Fitness (minimised) = w_makespan * longest_route + w_total * sum_of_routes
"""
import random


class Problem:
    """d_rt[r][t] : cost for robot r to reach task t first (includes any offset)
       d_tt[a][b] : path length between tasks a and b."""

    def __init__(self, d_rt, d_tt):
        self.n_r = len(d_rt)
        self.n_t = len(d_tt)
        self.d_rt, self.d_tt = d_rt, d_tt

    def routes(self, assign, order):
        r = [[] for _ in range(self.n_r)]
        for t in order:
            r[assign[t]].append(t)
        return r

    def route_cost(self, r, seq):
        if not seq:
            return 0.0
        c = self.d_rt[r][seq[0]]
        for a, b in zip(seq, seq[1:]):
            c += self.d_tt[a][b]
        return c

    def costs(self, routes):
        return [self.route_cost(r, s) for r, s in enumerate(routes)]


def fitness(prob, assign, order, w_make, w_total):
    cs = prob.costs(prob.routes(assign, order))
    return w_make * max(cs) + w_total * sum(cs)


def _greedy(prob, rng):
    """Seed individual: each task to the robot whose route grows least."""
    assign = [0] * prob.n_t
    seqs = [[] for _ in range(prob.n_r)]
    tasks = list(range(prob.n_t))
    rng.shuffle(tasks)
    for t in tasks:
        best, br = 1e18, 0
        for r in range(prob.n_r):
            s = seqs[r]
            inc = prob.d_rt[r][t] if not s else prob.d_tt[s[-1]][t]
            load = prob.route_cost(r, s) + inc
            if load < best:
                best, br = load, r
        assign[t] = br
        seqs[br].append(t)
    order = [t for s in seqs for t in s]
    return assign, order


def _ox(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n + 1), 2)) if n > 1 else (0, n)
    mid = p1[a:b]
    rest = [g for g in p2 if g not in mid]
    return rest[:a] + mid + rest[a:]


def _two_opt(prob, r, seq):
    best = prob.route_cost(r, seq)
    improved = True
    while improved:
        improved = False
        for i in range(len(seq) - 1):
            for j in range(i + 1, len(seq)):
                cand = seq[:i] + seq[i:j + 1][::-1] + seq[j + 1:]
                c = prob.route_cost(r, cand)
                if c + 1e-9 < best:
                    seq, best, improved = cand, c, True
    return seq


def run_ga(prob, population=100, generations=300, tournament=3, crossover_rate=0.9,
           mutation_rate=0.2, elitism=2, w_makespan=1.0, w_total=0.3, seed=None,
           log_every=10):
    rng = random.Random(seed)
    n_t, n_r = prob.n_t, prob.n_r
    if n_t == 0:
        return {'routes': [[] for _ in range(n_r)], 'costs': [0.0] * n_r,
                'fitness': 0.0, 'makespan': 0.0, 'total': 0.0, 'history': []}

    def rand_ind():
        o = list(range(n_t))
        rng.shuffle(o)
        return [rng.randrange(n_r) for _ in range(n_t)], o

    pop = [rand_ind() for _ in range(population)]
    for k in range(max(1, population // 10)):          # a few greedy seeds
        pop[k] = _greedy(prob, rng)
    fit = [fitness(prob, a, o, w_makespan, w_total) for a, o in pop]
    history = []

    def pick():
        c = rng.sample(range(len(pop)), min(tournament, len(pop)))
        return pop[min(c, key=lambda i: fit[i])]

    for gen in range(generations):
        ranked = sorted(range(len(pop)), key=lambda i: fit[i])
        if gen % log_every == 0 or gen == generations - 1:
            history.append((gen, fit[ranked[0]]))
        new = [(list(pop[i][0]), list(pop[i][1])) for i in ranked[:elitism]]
        while len(new) < population:
            (a1, o1), (a2, o2) = pick(), pick()
            if rng.random() < crossover_rate:
                a = [x if rng.random() < 0.5 else y for x, y in zip(a1, a2)]
                o = _ox(o1, o2, rng)
            else:
                a, o = list(a1), list(o1)
            if rng.random() < mutation_rate:
                m = rng.random()
                if m < 0.4:                              # reassign one task
                    a[rng.randrange(n_t)] = rng.randrange(n_r)
                elif m < 0.7 and n_t > 1:                # swap two tasks' order
                    i, j = rng.sample(range(n_t), 2)
                    o[i], o[j] = o[j], o[i]
                elif n_t > 1:                            # move a task to another robot
                    i, j = rng.sample(range(n_t), 2)
                    a[o[i]] = a[o[j]]
            new.append((a, o))
        pop = new
        fit = [fitness(prob, a, o, w_makespan, w_total) for a, o in pop]

    bi = min(range(len(pop)), key=lambda i: fit[i])
    assign, order = pop[bi]
    routes = prob.routes(assign, order)
    routes = [_two_opt(prob, r, s) for r, s in enumerate(routes)]   # final polish
    costs = prob.costs(routes)
    return {'routes': routes, 'costs': costs, 'makespan': max(costs), 'total': sum(costs),
            'fitness': w_makespan * max(costs) + w_total * sum(costs), 'history': history}
