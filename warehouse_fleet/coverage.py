"""Floor-area coverage tracker (pure python + numpy, no ROS).

A cell of the planning grid counts as covered once a robot has been within `radius` metres of it.
coverage % = covered free cells / all free cells of the occupancy map (inflated grid, i.e. floor a
robot centre could actually stand on).  Tracked per robot and for the whole fleet.
"""
import numpy as np


class Coverage:
    def __init__(self, grid, radius, names):
        self.grid = grid
        self.radius = float(radius)
        self.free = ~grid.blocked
        self.n_free = int(self.free.sum())
        self.names = list(names)
        rc = max(1, int(round(self.radius / grid.pres)))
        self.rc = rc
        jj, ii = np.mgrid[-rc:rc + 1, -rc:rc + 1]
        self.disk = (ii * ii + jj * jj) <= rc * rc
        self.reset()

    def reset(self):
        self.cov = {n: np.zeros_like(self.free) for n in self.names}
        self._last = {}

    def update(self, name, x, y):
        i, j = self.grid.to_cell(x, y)
        if self._last.get(name) == (i, j):
            return
        self._last[name] = (i, j)
        g, rc = self.grid, self.rc
        j0, j1 = max(0, j - rc), min(g.ny, j + rc + 1)
        i0, i1 = max(0, i - rc), min(g.nx, i + rc + 1)
        d = self.disk[j0 - (j - rc):j1 - (j - rc), i0 - (i - rc):i1 - (i - rc)]
        self.cov[name][j0:j1, i0:i1] |= d

    def percent(self, name=None):
        if self.n_free == 0:
            return 0.0
        if name is None:
            m = np.zeros_like(self.free)
            for a in self.cov.values():
                m |= a
        else:
            m = self.cov[name]
        return 100.0 * float((m & self.free).sum()) / self.n_free
