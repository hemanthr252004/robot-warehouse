"""Road network: robots may only drive along these roads (no ROS imports).

Nodes are named points.  Home bases ('home:<robot>') and task spots ('task:<id>') are added
automatically from the config; junctions come from cfg['roads']['junctions'].  Links join two
nodes with a straight road segment.  ALL routes are planned with A* (Euclidean heuristic,
which is admissible on a straight-segment road graph).
"""
import heapq
import math


class RoadNetwork:
    planner = 'A*'

    def __init__(self, cfg):
        rc = cfg['roads']
        self.pos = {n: (float(p[0]), float(p[1])) for n, p in rc['junctions'].items()}
        for r in cfg['robots']:
            self.pos['home:%s' % r['name']] = (float(r['x']), float(r['y']))
        for t in cfg['tasks']:
            self.pos['task:%d' % t['id']] = (float(t['x']), float(t['y']))
        self.adj = {n: {} for n in self.pos}
        self.links = []
        for a, b in rc['links']:
            for n in (a, b):
                if n not in self.pos:
                    raise ValueError("roads: link uses unknown node '%s'" % n)
            d = math.dist(self.pos[a], self.pos[b])
            self.adj[a][b] = d
            self.adj[b][a] = d
            self.links.append((a, b))
        self._cache = {}

    # ---- A* ----------------------------------------------------------------------
    def _astar(self, a, b, avoid=None):
        if a not in self.pos or b not in self.pos:
            return (math.inf, None)
        goal = self.pos[b]
        g, prev = {a: 0.0}, {}
        heap = [(math.dist(self.pos[a], goal), 0.0, a)]
        closed = set()
        while heap:
            _f, gd, n = heapq.heappop(heap)
            if n == b:
                break
            if n in closed:
                continue
            closed.add(n)
            for m, w in self.adj[n].items():
                if avoid and (m in avoid or frozenset((n, m)) in avoid):
                    continue
                nd = gd + w
                if nd < g.get(m, math.inf):
                    g[m], prev[m] = nd, n
                    heapq.heappush(heap, (nd + math.dist(self.pos[m], goal), nd, m))
        if b not in g:
            return (math.inf, None)
        nodes, n = [b], b
        while n != a:
            n = prev[n]
            nodes.append(n)
        return (g[b], nodes[::-1])

    # ---- queries ------------------------------------------------------------------
    def path(self, a, b):
        """Shortest road route a -> b (A*). Returns (length, [node names]) or (inf, None)."""
        key = (a, b)
        if key not in self._cache:
            self._cache[key] = self._astar(a, b)
        return self._cache[key]

    def path_avoid(self, a, b, avoid):
        """Shortest route a -> b that never enters a node / segment in `avoid` (not cached)."""
        return self._astar(a, b, avoid=set(avoid))

    def dist(self, a, b):
        return self.path(a, b)[0]

    def points(self, nodes):
        return [self.pos[n] for n in nodes]

    def nearest_node(self, p, kinds=('junction', 'task', 'home')):
        best, bd = None, math.inf
        for n, q in self.pos.items():
            kind = n.split(':')[0] if ':' in n else 'junction'
            if kind not in kinds:
                continue
            d = math.dist(p, q)
            if d < bd:
                best, bd = n, d
        return best, bd

    def is_connected(self, nodes=None):
        """True when every node in `nodes` (default: all) can reach the first one."""
        nodes = list(nodes or self.pos)
        seen, stack = {nodes[0]}, [nodes[0]]
        while stack:
            n = stack.pop()
            for m in self.adj[n]:
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        return all(n in seen for n in nodes)

    # ---- checking against the occupancy grid ----------------------------------------
    def check(self, is_free, step=0.05):
        """Returns [(a, b, first_blocked_point)] for every blocked node / road segment."""
        bad = []
        for n, p in self.pos.items():
            if not is_free(*p):
                bad.append((n, n, p))
        for a, b in self.links:
            pa, pb = self.pos[a], self.pos[b]
            k = max(1, int(math.dist(pa, pb) / step))
            for i in range(k + 1):
                t = i / k
                p = (pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t)
                if not is_free(*p):
                    bad.append((a, b, p))
                    break
        return bad
