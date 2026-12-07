"""Genetic algorithm for BALANCED batch assignment (no ROS imports).

Every robot receives exactly caps[r] tasks (15 tasks / 5 robots -> 3 each).
Chromosome : a permutation of the tasks, cut into consecutive blocks of size caps[r].
Fitness    : w_makespan * (longest robot workload) + w_total * (sum of workloads)  [lower=better]
cost[r][t] : round-trip road distance base_r -> task_t -> base_r (robots return after each task).
"""
import random


def _fitness(perm, cost, caps, wm, wt):
    loads, i = [], 0
    for r, c in enumerate(caps):
        loads.append(sum(cost[r][t] for t in perm[i:i + c]))
        i += c
    return wm * max(loads) + wt * sum(loads), loads


def _ox(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2)) if n > 1 else (0, 0)
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    seg = set(p1[a:b + 1])
    fill = [g for g in p2 if g not in seg]
    k = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[k]
            k += 1
    return child


def solve(cost, caps, population=100, generations=300, tournament=3, crossover_rate=0.9,
          mutation_rate=0.2, elitism=2, w_makespan=1.0, w_total=0.3, seed=None):
    R = len(caps)
    T = sum(caps)
    if T == 0:
        return {'routes': [[] for _ in range(R)], 'costs': [0.0] * R, 'makespan': 0.0,
                'total': 0.0, 'fitness': 0.0, 'history': []}
    rng = random.Random(seed)
    pop = []
    for _ in range(population):
        p = list(range(T))
        rng.shuffle(p)
        pop.append(p)
    scored = [(_fitness(p, cost, caps, w_makespan, w_total)[0], p) for p in pop]
    history = []
    for g in range(generations):
        scored.sort(key=lambda s: s[0])
        if g % 10 == 0:
            history.append((g, scored[0][0]))
        nxt = [(f, p[:]) for f, p in scored[:elitism]]
        while len(nxt) < population:
            pa = min(rng.sample(scored, min(tournament, len(scored))), key=lambda s: s[0])[1]
            pb = min(rng.sample(scored, min(tournament, len(scored))), key=lambda s: s[0])[1]
            child = _ox(pa, pb, rng) if rng.random() < crossover_rate else pa[:]
            if rng.random() < mutation_rate and T > 1:       # swap mutation
                i, j = rng.sample(range(T), 2)
                child[i], child[j] = child[j], child[i]
            if rng.random() < mutation_rate / 2 and T > 2:   # inversion mutation
                i, j = sorted(rng.sample(range(T), 2))
                child[i:j + 1] = child[i:j + 1][::-1]
            nxt.append((_fitness(child, cost, caps, w_makespan, w_total)[0], child))
        scored = nxt
    scored.sort(key=lambda s: s[0])
    best = scored[0][1]
    fit, loads = _fitness(best, cost, caps, w_makespan, w_total)
    routes, i = [], 0
    for r, c in enumerate(caps):
        blk = sorted(best[i:i + c], key=lambda t: cost[r][t])      # shortest trip first
        routes.append(blk)
        i += c
    history.append((generations, fit))
    return {'routes': routes, 'costs': loads, 'makespan': max(loads), 'total': sum(loads),
            'fitness': fit, 'history': history}
