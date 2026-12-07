"""No-ROS mission simulator: ideal unicycle robots driven by the real FleetCore.

Used by selftest.py and to compare layouts / algorithms.  It is NOT Gazebo: there is no wheel slip,
acceleration limit or physical collision - a 'contact' is two robots closer than `contact_m`.
"""
import math

from warehouse_fleet.allocation import Allocator
from warehouse_fleet.fleet_core import FleetCore
from warehouse_fleet.roads import RoadNetwork


def simulate(cfg, algorithm='svca_wcpga', task_ids=None, seed=7, grid=None, dt=0.1,
             max_time=6000.0, contact_m=0.5, coverage_radius=None, verbose=False,
             hooks=None, moved_log=None):
    """hooks: [(sim_time_s, fn(core, alloc, t))] called once when the time is reached."""
    from warehouse_fleet.coverage import Coverage
    roads = RoadNetwork(cfg)
    cov = None
    if grid is not None:
        cov = Coverage(grid, coverage_radius or cfg.get('coverage', {}).get('radius', 1.0),
                       [r['name'] for r in cfg['robots']])
    alloc = Allocator(cfg, roads)
    core = FleetCore(cfg, roads, cov)
    ids = task_ids if task_ids is not None else sorted(alloc.tasks)
    msg = alloc.allocate(algorithm, ids, seed=seed, reset=True)
    pose = {r['name']: [r['x'], r['y'], r.get('yaw', math.pi / 2)] for r in cfg['robots']}
    core.tick(0.0, {n: tuple(p) for n, p in pose.items()})        # start
    core.apply_allocation(msg)
    t, contacts, in_contact, min_d = 0.0, 0, set(), 9.0
    names = list(pose)
    ev = []
    hooks = sorted(hooks or [], key=lambda h: h[0])
    while t < max_time:
        t += dt
        while hooks and t >= hooks[0][0]:
            hooks.pop(0)[1](core, alloc, t, msg)
        cmds = core.tick(t, {n: tuple(p) for n, p in pose.items()})
        for n, (v, w) in cmds.items():
            p = pose[n]
            p[2] += w * dt
            p[0] += v * math.cos(p[2]) * dt
            p[1] += v * math.sin(p[2]) * dt
        if moved_log is not None:
            moved_log.append((t, {n: tuple(p[:2]) for n, p in pose.items()}))
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                d = math.dist(pose[names[i]][:2], pose[names[j]][:2])
                min_d = min(min_d, d)
                key = (names[i], names[j])
                if d < contact_m:
                    if key not in in_contact:
                        contacts += 1
                        in_contact.add(key)
                else:
                    in_contact.discard(key)
        if core.events:
            ev += core.events
            if verbose:
                for e in core.events:
                    print('%7.1f  %s' % (t, e))
            core.events.clear()
        if core.t_first is not None and core.all_done():
            break
    s = core.summary()
    return {'summary': s, 'rows': core.task_rows(), 'sim_time': t, 'finished': core.all_done(),
            'contacts': contacts, 'min_dist': min_d, 'alloc': msg, 'events': ev,
            'waits': sum(1 for e in ev if 'waiting' in e), 'detours': sum(1 for e in ev if 'detour' in e),
            'core': core}
