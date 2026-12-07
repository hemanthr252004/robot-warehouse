"""Layout builder: turns config/fleet_base.yaml into a map-checked config/fleet.yaml.

What it does (every new road / task is tested against the REAL occupancy grid, nothing blocked
is ever written):
  1. task bays      candidate tasks are attached to the nearest road with a short spur; if the spot
                    is blocked it is moved around until it fits, otherwise it is dropped
  2. extra roadways layout.optional_roads (2nd garage exit, extra cross roads) - kept only if free
  3. ring road      a perimeter road around the free floor, joined to the network by connectors
  4. fill-up        more task bays are added on the validated roads until layout.target_tasks
  5. attributes     weight_kg / priority for added tasks come from layout.extra_attributes
Run:   python3 -m warehouse_fleet.layout_builder [--base fleet_base.yaml] [--out fleet.yaml]
No ROS needed.  Pure python + numpy + PyYAML.
"""
import argparse
import math
import os
import sys
from collections import deque

import yaml

from warehouse_fleet.roads import RoadNetwork


# ---------------------------------------------------------------------------------- geometry
def seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def seg_cross(a, b, c, d):
    return (_ccw(a, c, d) * _ccw(b, c, d) < 0) and (_ccw(a, b, c) * _ccw(a, b, d) < 0)


def seg_seg_dist(a, b, c, d):
    if seg_cross(a, b, c, d):
        return 0.0
    return min(seg_dist(a, c, d), seg_dist(b, c, d), seg_dist(c, a, b), seg_dist(d, a, b))


def foot_on(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2 if L2 else 0.0
    return t, (a[0] + t * dx, a[1] + t * dy)


# ---------------------------------------------------------------------------------- builder
class Layout:
    def __init__(self, cfg, grid):
        self.cfg, self.grid = cfg, grid
        self.lc = cfg.get('layout', {})
        self.pos = {n: tuple(map(float, p)) for n, p in cfg['roads']['junctions'].items()}
        for r in cfg['robots']:
            self.pos['home:%s' % r['name']] = (float(r['x']), float(r['y']))
        self.links = [tuple(l) for l in cfg['roads']['links']]
        self.tasks = {}                      # key 'task:<id>' -> dict(id,x,y,weight_kg,priority)
        linked = {n for l in self.links for n in l}
        self.fixed = []                      # tasks that already have a road in the base config
        self.cands = []
        for t in cfg['tasks']:
            key = 'task:%d' % t['id']
            self.tasks[key] = dict(t)
            if key in linked:                  # candidates get a position only once they are placed
                self.pos[key] = (float(t['x']), float(t['y']))
                self.fixed.append(key)
            else:
                self.cands.append(key)
        self.report = []

    def log(self, s):
        self.report.append(s)
        print(s)

    # -- checks --------------------------------------------------------------------------------
    def _is_lane(self, a, b):
        if a.startswith('task:') or b.startswith('task:'):
            return False
        if a.startswith('home:') or b.startswith('home:'):
            return False
        if a.startswith('G') and b.startswith('G'):          # garage lane stays free of task bays
            return False
        return True

    def link_ok(self, a_name, b_name, pa, pb, skip_links=(), min_node=0.5, min_link=0.45):
        g = self.grid
        if not (g.is_free(*pa) and g.is_free(*pb) and g.line_free(pa, pb)):
            return False
        ends = {a_name, b_name}
        for n, q in self.pos.items():
            if n in ends:
                continue
            if seg_dist(q, pa, pb) < min_node:
                return False
        skip = {frozenset(s) for s in skip_links}
        for u, v in self.links:
            if frozenset((u, v)) in skip:
                continue
            if u in ends or v in ends:
                continue
            if seg_seg_dist(pa, pb, self.pos[u], self.pos[v]) < min_link:
                return False
        return True

    def site_ok(self, p, parent):
        """A task bay point must be free and clear of other nodes / roads (except its parent road)."""
        if not self.grid.is_free(*p):
            return False
        for n, q in self.pos.items():
            lim = 0.9 if n.startswith('task:') else 0.7
            if math.dist(p, q) < lim:
                return False
        pa = frozenset(parent)
        for u, v in self.links:
            if frozenset((u, v)) == pa:
                continue
            if seg_dist(p, self.pos[u], self.pos[v]) < 0.65:
                return False
        return True

    # -- attach a task bay to a lane ------------------------------------------------------------
    def lanes(self):
        return [(a, b) for a, b in self.links
                if self._is_lane(a, b) and self.grid.line_free(self.pos[a], self.pos[b])]

    def try_attach(self, key, p):
        """Try to connect task `key` at point p to the nearest lane. Returns True when done."""
        best = None
        for a, b in self.lanes():
            t, f = foot_on(p, self.pos[a], self.pos[b])
            if t < 0.0 or t > 1.0:                 # beyond the segment: use the nearer end junction
                t = min(1.0, max(0.0, t))
                f = (self.pos[a][0] + t * (self.pos[b][0] - self.pos[a][0]),
                     self.pos[a][1] + t * (self.pos[b][1] - self.pos[a][1]))
            d = math.dist(p, f)
            if 0.45 <= d <= 2.2 and (best is None or d < best[0]):
                best = (d, a, b, f)
        if best is None:
            return False
        _d, a, b, f = best
        if not self.site_ok(p, (a, b)):
            return False
        # reuse an end junction when the foot is practically on it
        for end in (a, b):
            if math.dist(f, self.pos[end]) < 0.35:
                if self.link_ok(end, key, self.pos[end], p):
                    self.links.append((end, key))
                    self.pos[key] = p
                    return True
                return False
        sname = 'S_' + key.split(':')[1]
        if not self.link_ok(sname, key, f, p, skip_links=[(a, b)]):
            return False
        self.links.remove((a, b)) if (a, b) in self.links else self.links.remove((b, a))
        self.pos[sname] = f
        self.links += [(a, sname), (sname, b), (sname, key)]
        self.pos[key] = p
        return True

    def place_candidate(self, key):
        t = self.tasks[key]
        nom = (float(t['x']), float(t['y']))
        # nominal spot, then fan out: slide along the road and change the spur length / side
        for key_p in self._fan(nom):
            if self.try_attach(key, key_p):
                t['x'], t['y'] = round(key_p[0], 2), round(key_p[1], 2)
                return True
        return False

    def _fan(self, nom):
        yield nom
        pts = []
        for r in (0.3, 0.6, 0.9, 1.2):
            for k in range(12):
                a = 2 * math.pi * k / 12
                pts.append((r, (nom[0] + r * math.cos(a), nom[1] + r * math.sin(a))))
        for _r, p in sorted(pts, key=lambda x: x[0]):
            yield p

    # -- optional roads -------------------------------------------------------------------------
    def add_optional_roads(self):
        for road in self.lc.get('optional_roads', []):
            name = road.get('name', '?')
            new_nodes = {n: tuple(map(float, p)) for n, p in (road.get('junctions') or {}).items()}
            snap_pos, snap_links = dict(self.pos), list(self.links)
            ok = True
            for n, p in new_nodes.items():
                if not self.grid.is_free(*p):
                    ok = False
                self.pos[n] = p
            added = []
            for a, b in road.get('links', []):
                if a not in self.pos or b not in self.pos:
                    ok = False
                    break
                if (a, b) in self.links or (b, a) in self.links:
                    continue
                if not self.link_ok(a, b, self.pos[a], self.pos[b]):
                    ok = False
                    break
                self.links.append((a, b))
                added.append((a, b))
            if ok:
                self.log('  + roadway %-12s KEPT   (%d new links)' % (name, len(added)))
            else:
                self.pos, self.links = snap_pos, snap_links
                self.log('  - roadway %-12s DROPPED (blocked by an obstacle or too close to a bay)' % name)

    # -- ring road --------------------------------------------------------------------------------
    def _free_component(self):
        g = self.grid
        start = g.snap_cell(*self.pos[next(n for n in self.pos if n.startswith('home:'))])
        seen = {start}
        dq = deque([start])
        while dq:
            i, j = dq.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < g.nx and 0 <= nj < g.ny and (ni, nj) not in seen and not g.blocked[nj, ni]:
                    seen.add((ni, nj))
                    dq.append((ni, nj))
        xs = [g.to_world(i, j)[0] for i, j in seen]
        ys = [g.to_world(i, j)[1] for i, j in seen]
        return min(xs), max(xs), min(ys), max(ys)

    def add_ring(self):
        rc = self.lc.get('ring') or {}
        if not rc.get('enabled', False):
            return
        x0, x1, y0, y1 = self._free_component()
        ins, sp = float(rc.get('inset', 0.9)), float(rc.get('spacing', 2.0))
        x0, x1, y0, y1 = x0 + ins, x1 - ins, y0 + ins, y1 - ins
        if x1 - x0 < 3 or y1 - y0 < 3:
            self.log('  - ring road skipped (free area too small)')
            return
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        samples, inward = [], []
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            n = max(1, int(round(math.dist(a, b) / sp)))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            for s in range(n):
                t = s / n
                p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                d = (cx - p[0], cy - p[1])
                L = math.hypot(*d) or 1
                samples.append(p)
                inward.append((d[0] / L, d[1] / L))
        nodes = []
        for p, d in zip(samples, inward):
            q = None
            for step in range(0, 17):                       # slide towards the middle up to 1.6 m
                c = (p[0] + d[0] * 0.1 * step, p[1] + d[1] * 0.1 * step)
                if self.grid.is_free(*c):
                    q = c
                    break
            nodes.append(q)
        names = ['P%d' % (i + 1) for i in range(len(nodes))]
        snap_pos, snap_links = dict(self.pos), list(self.links)
        for nm, q in zip(names, nodes):
            if q is not None:
                self.pos[nm] = q
        n_ring = 0
        for i in range(len(nodes)):
            j = (i + 1) % len(nodes)
            if nodes[i] is None or nodes[j] is None:
                continue
            if self.link_ok(names[i], names[j], self.pos[names[i]], self.pos[names[j]], min_node=0.45):
                self.links.append((names[i], names[j]))
                n_ring += 1
        # connectors to the existing network
        junctions = [n for n in snap_pos if not n.startswith(('task:', 'home:'))]
        cand = []
        for i, nm in enumerate(names):
            if nodes[i] is None:
                continue
            for jn in junctions:
                d = math.dist(self.pos[nm], self.pos[jn])
                if d <= float(rc.get('max_connector', 6.0)):
                    cand.append((d, i, nm, jn))
        cand.sort()
        want, taken_i, used_j, conn = int(rc.get('connectors', 6)), [], set(), 0
        gap = max(2, len(nodes) // (2 * max(1, want)))
        for d, i, nm, jn in cand:
            if conn >= want:
                break
            if jn in used_j or any(min(abs(i - k), len(nodes) - abs(i - k)) < gap for k in taken_i):
                continue
            if self.link_ok(nm, jn, self.pos[nm], self.pos[jn], min_node=0.45):
                self.links.append((nm, jn))
                taken_i.append(i)
                used_j.add(jn)
                conn += 1
        # keep only ring nodes that are really connected to the robots' bases
        reach = self._reachable('home:%s' % self.cfg['robots'][0]['name'])
        keep = {nm for nm in names if nm in reach}
        for nm in names:
            if nm not in keep:
                self.pos.pop(nm, None)
        self.links = [l for l in self.links if l[0] in self.pos and l[1] in self.pos]
        if conn == 0 or not keep:
            self.pos, self.links = snap_pos, snap_links
            self.log('  - ring road DROPPED (no free connector to the existing roads)')
        else:
            self.log('  + ring road KEPT   (%d nodes, %d connectors, %d/%d ring segments free)'
                     % (len(keep), conn, n_ring, len(nodes)))

    def _reachable(self, src):
        adj = {}
        for a, b in self.links:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        seen, st = {src}, [src]
        while st:
            n = st.pop()
            for m in adj.get(n, ()):
                if m not in seen:
                    seen.add(m)
                    st.append(m)
        return seen

    # -- fill up to the target ------------------------------------------------------------------------
    def fill_tasks(self, target):
        extra = list(self.lc.get('extra_attributes') or [{'weight_kg': 1, 'priority': 'normal'}])
        nxt = max([t['id'] for t in self.tasks.values()] + [0]) + 1
        added = 0
        while len(self.tasks) < target:
            sites = []
            task_pts = [self.pos[k] for k in self.tasks]
            for a, b in self.lanes():
                pa, pb = self.pos[a], self.pos[b]
                L = math.dist(pa, pb)
                if L < 1.2:
                    continue
                nx_, ny_ = -(pb[1] - pa[1]) / L, (pb[0] - pa[0]) / L
                s = 0.6
                while s < L - 0.5:
                    f = (pa[0] + (pb[0] - pa[0]) * s / L, pa[1] + (pb[1] - pa[1]) * s / L)
                    for side in (1, -1):
                        for lat in (0.8, 1.0, 1.3):
                            p = (f[0] + side * nx_ * lat, f[1] + side * ny_ * lat)
                            md = min((math.dist(p, q) for q in task_pts), default=9.0)
                            sites.append((-md, p))
                    s += 1.0
            sites.sort(key=lambda x: x[0])
            placed = False
            for _md, p in sites[:400]:
                key = 'task:%d' % nxt
                if self.try_attach(key, p):
                    at = extra[added % len(extra)]
                    self.tasks[key] = {'id': nxt, 'x': round(p[0], 2), 'y': round(p[1], 2),
                                       'weight_kg': at['weight_kg'], 'priority': at['priority']}
                    nxt += 1
                    added += 1
                    placed = True
                    break
            if not placed:
                self.log('  ! could not find room for more task bays (have %d of %d)'
                         % (len(self.tasks), target))
                break
        return added

    # -- run everything -----------------------------------------------------------------------------------
    def build(self):
        self.log('Layout builder')
        dropped = []
        for key in self.cands:
            if not self.place_candidate(key):
                dropped.append(key)
                self.tasks.pop(key)
        self.log('  task bays: %d fixed + %d candidates placed, %d dropped (blocked)%s'
                 % (len(self.fixed), len(self.cands) - len(dropped), len(dropped),
                    (' -> ' + ', '.join(d.split(':')[1] for d in dropped)) if dropped else ''))
        self.add_optional_roads()
        self.add_ring()
        added = self.fill_tasks(int(self.lc.get('target_tasks', len(self.tasks))))
        if added:
            self.log('  task bays added automatically on validated roads: %d' % added)
        return self.finish()

    def finish(self):
        # renumber 1..N (fixed first, then in id order), keep road names consistent
        order = sorted(self.tasks, key=lambda k: (k not in self.fixed, self.tasks[k]['id']))
        new_id = {k: i + 1 for i, k in enumerate(order)}
        ren = {k: 'task:%d' % i for k, i in new_id.items()}
        for old in list(self.pos):
            if old.startswith('S_'):
                ren[old] = 'S%d' % new_id['task:' + old[2:]] if ('task:' + old[2:]) in new_id else old
        links = [(ren.get(a, a), ren.get(b, b)) for a, b in self.links]
        junctions = {ren.get(n, n): [round(p[0], 3), round(p[1], 3)] for n, p in self.pos.items()
                     if not n.startswith(('task:', 'home:'))}
        out = dict(self.cfg)
        out.pop('layout', None)
        out['tasks'] = [{'id': new_id[k], 'x': round(self.tasks[k]['x'], 2),
                         'y': round(self.tasks[k]['y'], 2),
                         'weight_kg': self.tasks[k]['weight_kg'],
                         'priority': self.tasks[k]['priority']} for k in order]
        out['roads'] = {'junctions': junctions, 'links': [list(l) for l in links]}
        self.log('  final: %d tasks, %d junctions, %d road links' % (len(order), len(junctions), len(links)))
        return out


def base_problems(cfg, grid):
    """Blocked parts of the ORIGINAL network (before the builder touched anything)."""
    roads = RoadNetwork(cfg)
    linked = {n for l in cfg['roads']['links'] for n in l}
    out = []
    for a, b, p in roads.check(grid.is_free):
        if (a == b and a not in linked) or (a != b and (a not in linked or b not in linked)):
            continue                         # candidate tasks without a road yet
        out.append((a, b, p, roads.pos[a], roads.pos[b]))
    return out


def verify(cfg, grid, inherited=()):
    """Independent check of the finished config. Returns (problems, text).
    `inherited` = base_problems() - blocked spots that were already in your original roads."""
    roads = RoadNetwork(cfg)
    bad = roads.check(grid.is_free)
    lines, problems = [], 0
    for a, b, p in bad:
        if any(seg_dist(p, i[3], i[4]) < 0.12 for i in inherited):
            lines.append('WARNING (already blocked in your original roads) %s -> %s near (%.2f, %.2f)'
                         % (a, b, p[0], p[1]))
            continue
        problems += 1
        lines.append('BLOCKED %s -> %s near (%.2f, %.2f)' % (a, b, p[0], p[1]))
    import math as _m
    for r in cfg['robots']:
        for t in cfg['tasks']:
            if not _m.isfinite(roads.dist('home:%s' % r['name'], 'task:%d' % t['id'])):
                problems += 1
                lines.append('UNREACHABLE task %d from %s' % (t['id'], r['name']))
    return problems, lines


def write_yaml(cfg, path, header):
    with open(path, 'w') as f:
        f.write(header)
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None, width=110)


def main(argv=None):
    from warehouse_fleet.config import make_grid, pkg_dir
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=os.path.join(pkg_dir(), 'config', 'fleet_base.yaml'))
    ap.add_argument('--out', default=os.path.join(pkg_dir(), 'config', 'fleet.yaml'))
    a = ap.parse_args(argv)
    with open(a.base) as f:
        cfg = yaml.safe_load(f)
    grid = make_grid(cfg)
    inherited = base_problems(cfg, grid)
    for i in inherited:
        print('WARNING: your original network is blocked between %s and %s near (%.2f, %.2f)'
              % (i[0], i[1], i[2][0], i[2][1]))
    lay = Layout(cfg, grid)
    out = lay.build()
    problems, lines = verify(out, grid, inherited)
    for l in lines:
        print(l)
    print('verification: %d problems' % problems)
    if problems:
        print('NOT written (fix the problems above first)')
        return 1
    write_yaml(out, a.out, '# GENERATED by warehouse_fleet.layout_builder from fleet_base.yaml - edit the base file, '
                           'then re-run the builder.\n')
    print('written', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
