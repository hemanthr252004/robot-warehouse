"""Occupancy grid, A* path planner and Dijkstra distance fields (pure python, no ROS)."""
import heapq
import math

import numpy as np

SQRT2 = math.sqrt(2.0)
NEIGH = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
         (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]


def read_pgm(path):
    with open(path, 'rb') as f:
        data = f.read()
    parts = data.split(b'\n', 3)          # P5 / w h / maxval / pixels
    w, h = (int(v) for v in parts[1].split())
    return np.frombuffer(parts[3], dtype=np.uint8, count=w * h).reshape(h, w)


class GridMap:
    def __init__(self, pgm_path, resolution, origin, plan_res=0.1,
                 inflate=0.4, extra_rects=()):
        img = read_pgm(pgm_path)[::-1]          # row index now increases with +y
        self.res = float(resolution)
        self.ox, self.oy = float(origin[0]), float(origin[1])
        occ = img < 240                         # occupied OR unknown -> not drivable
        self.raw_unknown = (img > 150) & (img < 240)
        # shelf racks / obstacles that the lidar map does not show
        for (x0, y0, x1, y1) in extra_rects:
            i0, i1 = int((x0 - self.ox) / self.res), int(math.ceil((x1 - self.ox) / self.res))
            j0, j1 = int((y0 - self.oy) / self.res), int(math.ceil((y1 - self.oy) / self.res))
            occ[max(j0, 0):j1, max(i0, 0):i1] = True
        self.raw_blocked = occ.copy()
        # inflate by robot radius + safety margin
        r = int(math.ceil(inflate / self.res))
        infl = occ.copy()
        H, W = occ.shape
        for dj in range(-r, r + 1):
            for di in range(-r, r + 1):
                if di * di + dj * dj > r * r or (di == 0 and dj == 0):
                    continue
                sh = np.zeros_like(occ)
                sj0, sj1 = max(0, -dj), min(H, H - dj)
                si0, si1 = max(0, -di), min(W, W - di)
                sh[sj0 + dj:sj1 + dj, si0 + di:si1 + di] = occ[sj0:sj1, si0:si1]
                infl |= sh
        k = max(1, int(round(plan_res / self.res)))
        H2, W2 = (H // k) * k, (W // k) * k
        self.blocked = infl[:H2, :W2].reshape(H2 // k, k, W2 // k, k).any(axis=(1, 3))
        self.pres = self.res * k
        self.ny, self.nx = self.blocked.shape
        self._flat_blocked = self.blocked.ravel().tolist()

    # ---- coordinates -------------------------------------------------------------
    def to_cell(self, x, y):
        i = int((x - self.ox) / self.pres)
        j = int((y - self.oy) / self.pres)
        return min(max(i, 0), self.nx - 1), min(max(j, 0), self.ny - 1)

    def to_world(self, i, j):
        return (self.ox + (i + 0.5) * self.pres, self.oy + (j + 0.5) * self.pres)

    def is_free(self, x, y):
        i, j = self.to_cell(x, y)
        return not self.blocked[j, i]

    def snap_cell(self, x, y):
        """Cell containing (x,y), or the nearest free cell (BFS) if it is blocked."""
        i, j = self.to_cell(x, y)
        if not self.blocked[j, i]:
            return i, j
        seen = {(i, j)}
        frontier = [(i, j)]
        for _ in range(60):
            nxt = []
            for ci, cj in frontier:
                for di, dj, _c in NEIGH:
                    ni, nj = ci + di, cj + dj
                    if 0 <= ni < self.nx and 0 <= nj < self.ny and (ni, nj) not in seen:
                        if not self.blocked[nj, ni]:
                            return ni, nj
                        seen.add((ni, nj))
                        nxt.append((ni, nj))
            frontier = nxt
        return i, j

    # ---- search ------------------------------------------------------------------
    def dijkstra_field(self, x, y):
        """Path length (m) from (x,y) to every cell; inf where unreachable."""
        nx, ny, blk = self.nx, self.ny, self._flat_blocked
        si, sj = self.snap_cell(x, y)
        dist = [math.inf] * (nx * ny)
        s = sj * nx + si
        dist[s] = 0.0
        heap = [(0.0, s)]
        steps = [(di, dj, c * self.pres) for di, dj, c in NEIGH]
        pop, push = heapq.heappop, heapq.heappush
        while heap:
            d, u = pop(heap)
            if d > dist[u]:
                continue
            ui, uj = u % nx, u // nx
            for di, dj, c in steps:
                vi, vj = ui + di, uj + dj
                if 0 <= vi < nx and 0 <= vj < ny:
                    v = vj * nx + vi
                    if blk[v]:
                        continue
                    if di and dj and (blk[uj * nx + vi] or blk[vj * nx + ui]):
                        continue            # no corner cutting
                    nd = d + c
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
        return np.array(dist).reshape(ny, nx)

    def astar(self, a, b):
        """Smoothed obstacle-free path [(x,y), ...] from a to b, or None."""
        nx, ny, blk = self.nx, self.ny, self._flat_blocked
        si, sj = self.snap_cell(*a)
        gi, gj = self.snap_cell(*b)
        s, g = sj * nx + si, gj * nx + gi
        best = {s: 0.0}
        parent = {}
        heap = [(0.0, s)]
        closed = set()
        while heap:
            _, u = heapq.heappop(heap)
            if u == g:
                break
            if u in closed:
                continue
            closed.add(u)
            ui, uj = u % nx, u // nx
            for di, dj, c in NEIGH:
                vi, vj = ui + di, uj + dj
                if not (0 <= vi < nx and 0 <= vj < ny):
                    continue
                v = vj * nx + vi
                if blk[v] or v in closed:
                    continue
                if di and dj and (blk[uj * nx + vi] or blk[vj * nx + ui]):
                    continue
                nd = best[u] + c
                if nd < best.get(v, math.inf):
                    best[v] = nd
                    parent[v] = u
                    dx, dy = abs(vi - gi), abs(vj - gj)
                    h = (dx + dy) + (SQRT2 - 2) * min(dx, dy)
                    heapq.heappush(heap, (nd + h, v))
        if g not in best:
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(parent[cells[-1]])
        cells.reverse()
        pts = self._smooth([self.to_world(c % nx, c // nx) for c in cells])
        if self.is_free(*a):
            pts[0] = (float(a[0]), float(a[1]))
        if self.is_free(*b):
            pts[-1] = (float(b[0]), float(b[1]))
        return pts

    def line_free(self, p, q):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / (self.pres * 0.5)))
        for k in range(n + 1):
            t = k / n
            if not self.is_free(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])):
                return False
        return True

    def _smooth(self, pts):
        """String-pulling: drop waypoints that have a free line of sight."""
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.line_free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out


class DistanceOracle:
    """Cached obstacle-aware path lengths between arbitrary points."""

    def __init__(self, grid):
        self.grid = grid
        self._fields = {}

    def field(self, p, cache=True):
        key = (round(p[0], 2), round(p[1], 2))
        f = self._fields.get(key)
        if f is None:
            f = self.grid.dijkstra_field(*p)
            if cache:
                self._fields[key] = f
        return f

    def dist(self, a, b, cache=True):
        i, j = self.grid.snap_cell(*b)
        d = float(self.field(a, cache)[j, i])
        return d if math.isfinite(d) else 1e4
