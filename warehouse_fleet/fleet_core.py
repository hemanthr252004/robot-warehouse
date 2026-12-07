"""Task coordination state machine + road follower (no ROS imports -> unit-testable).

Task states : pending -> assigned -> active -> done            (or failed / cancelled)
Robot states: waiting, idle (at base), moving, working, returning, charging (at base)

* Every robot has its own cruise speed (m/s), payload (kg), priority (1 = highest) and role.
  The `premium_dedicated` robots are the only ones that carry premium tasks.  At every departure a
  robot takes a premium task first if it has one; when none is waiting the premium robots work on
  normal tasks (until the next premium task shows up).
* STOP / PAUSE / RESUME act on individual robots (or all).  The internal clock only freezes when
  every robot is held.
* Simulated battery: below `battery.low` a robot goes off duty - its waiting tasks are rescheduled
  to other robots, it finishes its trip, parks at base and charges to `battery.resume`.  If every
  on-duty robot is low, only `battery.all_low_charge` robots charge at once.  A robot never starts
  a trip that would take it under `battery.reserve`.
* A robot only leaves base when it can reserve EVERY road node of its round trip
  (base -> task -> base) -> no deadlock.  Routes are A* routes.
"""
import math


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


TERMINAL = ('done', 'failed', 'cancelled')
AT_BASE = ('idle', 'waiting', 'charging')

BATTERY_DEFAULTS = dict(low=30.0, resume=75.0, reserve=5.0, all_low_charge=2, drain_per_m=0.22,
                        drain_per_kg_m=0.03, work_per_s=0.05, idle_per_s=0.004, charge_per_s=0.12)


class Robot:
    def __init__(self, idx, name, home, speed, payload, priority, dedicated, battery):
        self.idx, self.name, self.home = idx, name, home
        self.speed, self.payload = float(speed), float(payload)
        self.priority, self.dedicated = int(priority), bool(dedicated)
        self.home_node = 'home:%s' % name
        self.node = self.home_node
        self.pose = None
        self.state = 'waiting'
        self.queue = []
        self.active = None
        self.loaded = None              # task whose load is on board (set at the task, cleared at the base)
        self.topping = False            # idle at base and charging while waiting (hybrid, premium robots only)
        self.path, self.nodes, self.trip, self.wp = [], [], [], 0
        self.dest = None
        self.dwell_until = 0.0
        self.ready_at = 0.0
        self.blocked_since = None
        self.ignore_yield_until = 0.0
        self.brake_since = None
        self.ignore_brake_until = 0.0
        self.waiting_logged = False
        self.last_tid = None
        self.hold = None                 # None | 'paused' | 'estop'
        self.hold_v = 0.0
        self.off_duty = False            # low battery: no new work, charge at base
        self.battery = float(battery)
        self.reset_stats()

    @property
    def role(self):
        return 'premium' if self.dedicated else 'normal'

    def reset_stats(self):
        self.done = 0
        self.prem_done = 0
        self.kg = 0.0
        self.distance = 0.0
        self.busy = 0.0
        self.energy = 0.0
        self.charges = 0
        self.charge_time = 0.0
        self.min_battery = self.battery
        self._last_xy = None


class FleetCore:
    def __init__(self, cfg, roads, coverage=None):
        self.cfg, self.roads, self.coverage = cfg, roads, coverage
        self.c = cfg['control']
        dflt = float(self.c.get('max_speed', 0.8))
        self.bat = dict(BATTERY_DEFAULTS)
        bc = cfg.get('battery', {}) or {}
        self.bat.update({k: v for k, v in bc.items() if k in BATTERY_DEFAULTS})
        start = bc.get('start', 100.0)
        self.premium_fallback = bool((cfg.get('allocation') or {}).get('premium_fallback', True))
        self.robots = {}
        for i, r in enumerate(cfg['robots']):
            b0 = start.get(r['name'], 100.0) if isinstance(start, dict) else float(start)
            self.robots[r['name']] = Robot(i, r['name'], (r['x'], r['y']), r.get('speed', dflt),
                                           r.get('payload_kg', 99), r.get('priority', i + 1),
                                           r.get('premium_dedicated', False), b0)
        self.meta = {t['id']: {'weight': float(t.get('weight_kg', 1)),
                               'premium': t.get('priority', 'normal') == 'premium'}
                     for t in cfg['tasks']}
        self.tasks, self.task_node = {}, {}
        if cfg.get('fleet_manager', {}).get('preload_tasks', True):
            for t in cfg['tasks']:
                self.tasks[t['id']] = (t['x'], t['y'])
                self.task_node[t['id']] = 'task:%d' % t['id']
        self.task_state = {t: 'pending' for t in self.tasks}
        self.task_robot = {}
        self.seq = 0
        self.alloc_info = {}
        self.started = False
        self.t0 = 0.0
        self.max_out = int(self.c.get('max_robots_out', 1))
        self.policy = self.c.get('turn_policy', 'robot_by_robot')
        self.turn = None
        self._go = set()
        self.owner = {}
        self.events = []
        self.pool = []                     # tasks nobody can take right now (all capable robots off duty)
        self.resched = 0
        self._pause_t = None               # clock freeze (only while EVERY robot is held)
        self._pause_acc = 0.0
        self._last_v = None
        self._reset_run_data()
        self.run = {'id': 0, 'algorithm': '', 'label': '', 'selected': sorted(self.tasks)}

    def _reset_run_data(self):
        self.task_start, self.task_kpi, self.return_kpi, self.rec = {}, {}, {}, {}
        self.t_first = None
        self.t_last = None
        self.run_closed = False
        self.pool = []
        self.resched = 0

    # ---- helpers ----------------------------------------------------------------------
    def is_premium(self, tid):
        return bool(self.meta.get(tid, {}).get('premium', False))

    def weight(self, tid):
        return self.meta.get(tid, {}).get('weight', 0.0)

    def at_base(self):
        return all(r.state in AT_BASE and r.active is None for r in self.robots.values())

    def _on_duty(self, r):
        return not r.off_duty and r.state != 'charging'

    # ---- allocation ---------------------------------------------------------------
    def apply_allocation(self, alloc):
        if alloc.get('reset'):
            if self.started and not self.at_base():
                self.events.append('START ignored: robots are still out on a run. Wait for them to '
                                   'be home (or press ABORT RUN) and try again.')
                return False
            self._reset_for_run(alloc)
        for tid, p in alloc['tasks'].items():
            tid = int(tid)
            self.tasks[tid] = (p[0], p[1])
            self.task_state.setdefault(tid, 'pending')
        for tid, m in alloc.get('meta', {}).items():
            self.meta[int(tid)] = {'weight': float(m['weight']), 'premium': bool(m['premium'])}
        for tid, node in alloc.get('task_nodes', {}).items():
            self.task_node[int(tid)] = node
        for tid in alloc.get('orphans', []):
            if self.task_state.get(tid) == 'pending':
                self.task_state[tid] = 'failed'
                self.events.append('task %d failed: no robot may carry it (%.0f kg%s)' % (
                    tid, self.weight(tid), ', premium' if self.is_premium(tid) else ''))
        queued = {t for r in self.robots.values() for t in r.queue}
        for name, info in alloc['robots'].items():
            if name not in self.robots:
                continue
            for t in info['queue']:
                if self.task_state.get(t) == 'pending' and t not in queued:
                    self.robots[name].queue.append(t)
                    self.task_state[t] = 'assigned'
                    self.task_robot[t] = name
                    queued.add(t)
        self.seq = alloc.get('seq', self.seq + 1)
        self.alloc_info = {k: alloc.get(k) for k in (
            'algorithm', 'label', 'makespan', 'total', 'premium_mean', 'cv', 'score',
            'runtime_s', 'history')}
        if alloc.get('algorithm'):
            self.run['algorithm'] = alloc['algorithm']
            self.run['label'] = alloc.get('label', alloc['algorithm'])
        self.run_closed = False
        if self.started:
            for r in self.robots.values():              # robots that are charging / off duty hand work on
                if r.queue and not self._on_duty(r):
                    moved, r.queue = list(r.queue), []
                    self._pool_add(self._reassign(moved, exclude=r))
        return True

    def _reset_for_run(self, alloc):
        sel = [int(t) for t in alloc.get('selected', alloc['tasks'].keys())]
        self.tasks = {t: tuple(alloc['tasks'][str(t)]) for t in sel if str(t) in alloc['tasks']}
        self.task_node = {t: alloc['task_nodes'][str(t)] for t in self.tasks}
        self.task_state = {t: 'pending' for t in self.tasks}
        self.task_robot = {}
        for r in self.robots.values():
            r.queue, r.active, r.last_tid = [], None, None
            r.reset_stats()
        self._reset_run_data()
        if self.coverage:
            self.coverage.reset()
        self.run = {'id': alloc.get('run_id', self.run['id'] + 1), 'algorithm': '', 'label': '',
                    'selected': sorted(self.tasks)}
        self.events.append('new run #%s: %d tasks selected' % (self.run['id'], len(self.tasks)))

    # ---- operator commands ---------------------------------------------------------
    def command(self, cmd, robots=None):
        """cmd: pause | resume | estop | abort.  robots: list of names (None / [] = every robot)."""
        names = [n for n in (robots or list(self.robots)) if n in self.robots]
        who = 'ALL robots' if len(names) == len(self.robots) else ', '.join(names)
        v = self._last_v or 0.0
        if cmd in ('pause', 'estop'):
            for n in names:
                r = self.robots[n]
                if r.hold is None:
                    r.hold_v = v
                r.hold = 'estop' if cmd == 'estop' or r.hold == 'estop' else 'paused'
            self.events.append(('EMERGENCY STOP: %s halted' if cmd == 'estop' else 'PAUSED: %s') % who)
        elif cmd == 'resume':
            for n in names:
                r = self.robots[n]
                if r.hold is not None:
                    shift = max(0.0, (self._last_v or 0.0) - r.hold_v)
                    r.dwell_until += shift
                    r.ready_at += shift
                    r.hold = None
            self.events.append('RESUMED: %s' % who)
        elif cmd == 'abort':
            n = 0
            for r in self.robots.values():
                n += len(r.queue)
                for t in r.queue:
                    self.task_state[t] = 'cancelled'
                r.queue = []
            for t, s in self.task_state.items():
                if s in ('pending', 'assigned'):
                    self.task_state[t] = 'cancelled'
            self.pool = []
            self.events.append('RUN ABORTED: %d queued tasks cancelled, robots finish their trip '
                               'and return to base' % n)

    # ---- main tick ----------------------------------------------------------------
    def tick(self, now, poses):
        for name, p in poses.items():
            if name in self.robots:
                self.robots[name].pose = p
        cmds = {n: (0.0, 0.0) for n in self.robots}
        if self.started and all(r.hold for r in self.robots.values()):
            if self._pause_t is None:                    # every robot held -> freeze the clock
                self._pause_t = now
            return cmds
        if self._pause_t is not None:
            self._pause_acc += now - self._pause_t
            self._pause_t = None
        v_now = now - self._pause_acc
        dt = 0.0 if self._last_v is None else max(0.0, min(0.5, v_now - self._last_v))
        self._last_v = v_now
        now = v_now
        if not self.started:
            if (self.c.get('auto_start', True) and
                    all(r.pose is not None for r in self.robots.values())):
                self.started = True
                self.t0 = now
                for r in self.robots.values():
                    r.state = 'idle'
                    self.owner[r.home_node] = r.name
                    r.ready_at = now + r.idx * self.c.get('start_stagger', 1.5)
            return cmds
        self._manage_energy(now)
        self._go = self._grant_departures(now)
        for r in self.robots.values():
            if not r.hold:
                cmds[r.name] = self._step(r, now)
            moved = self._account(r, dt)
            self._battery(r, dt, moved, now)
        if self.t_first is not None and self.all_done() and not self.run_closed:
            self.run_closed = True
            self.t_last = now
        return cmds

    def _account(self, r, dt):
        """busy time, distance, coverage.  Returns metres moved this tick."""
        if r.pose is None:
            return 0.0
        x, y = r.pose[0], r.pose[1]
        moved = 0.0
        if not r.hold and r.state in ('moving', 'returning', 'working', 'unloading'):
            r.busy += dt
        if r.state in ('moving', 'returning') and r._last_xy is not None:
            d = math.hypot(x - r._last_xy[0], y - r._last_xy[1])
            if d < 1.0:
                moved = d
                r.distance += d
        r._last_xy = (x, y)
        if self.coverage is not None and r.state != 'waiting':
            self.coverage.update(r.name, x, y)
        return moved

    # ---- battery ----------------------------------------------------------------------
    def _battery(self, r, dt, moved, now):
        b = self.bat
        if r.state == 'waiting':
            return
        if r.state == 'idle' and r.topping:
            r.battery = min(100.0, r.battery + b['charge_per_s'] * dt)
            r.charge_time += dt
            if r.battery >= 100.0:
                r.topping = False
            return
        if r.state == 'charging':
            r.battery = min(100.0, r.battery + b['charge_per_s'] * dt)
            r.charge_time += dt
            if r.battery >= b['resume']:
                r.state = 'idle'
                r.off_duty = False
                r.ready_at = now
                self.events.append('%s charged to %.0f%% - back on duty' % (r.name, r.battery))
            return
        use = b['idle_per_s'] * dt
        if r.state in ('moving', 'returning'):
            per_m = b['drain_per_m']
            if r.state == 'returning' and r.loaded is not None:
                per_m += b['drain_per_kg_m'] * self.weight(r.loaded)
            use += moved * per_m
        elif r.state in ('working', 'unloading'):
            use += b['work_per_s'] * dt
        use = min(use, r.battery)
        r.battery -= use
        r.energy += use
        r.min_battery = min(r.min_battery, r.battery)

    def _trip_energy(self, r, tid):
        node = self.task_node[tid]
        out = self.roads.dist(r.home_node, node)
        back = self.roads.dist(node, r.home_node)
        if not (math.isfinite(out) and math.isfinite(back)):
            return 0.0
        b = self.bat
        return ((out + back) * b['drain_per_m'] + back * b['drain_per_kg_m'] * self.weight(tid)
                + 2 * self.c.get('dwell_time', 2.0) * b['work_per_s'])

    def _manage_energy(self, now):
        b = self.bat
        on = [r for r in self.robots.values() if self._on_duty(r) and r.state != 'waiting']
        healthy = [r for r in on if r.battery >= b['low']]
        lows = sorted((r for r in on if r.battery < b['low']), key=lambda r: r.battery)
        if lows:
            if healthy:
                flag = lows
            else:                                        # every on-duty robot is low
                off = sum(1 for r in self.robots.values() if r.off_duty or r.state == 'charging')
                flag = lows[:max(0, int(b['all_low_charge']) - off)]
                if flag:
                    self.events.append('ALL robots below %.0f%% - only %d charge at a time'
                                       % (b['low'], int(b['all_low_charge'])))
            for r in flag:
                self._set_off_duty(r, 'battery %.0f%% < %.0f%%' % (r.battery, b['low']))
        if self.pool:
            self.pool = self._reassign(self.pool, exclude=None, quiet=True)

    def _set_off_duty(self, r, why):
        if r.off_duty:
            return
        r.off_duty = True
        self.events.append('%s off duty (%s)' % (r.name, why))
        if r.queue:
            moved, r.queue = list(r.queue), []
            self._pool_add(self._reassign(moved, exclude=r))
        if r.state == 'idle' and r.active is None:
            self._start_charging(r)

    def _pool_add(self, tids):
        for t in tids:
            if t not in self.pool:
                self.pool.append(t)

    def _start_charging(self, r):
        r.state = 'charging'
        r.charges += 1
        self.events.append('%s charging at base (%.0f%% -> %.0f%%)' % (r.name, r.battery, self.bat['resume']))

    def _load_est(self, r):
        """Seconds of queued work (round trips at the robot's own speed)."""
        t = 0.0
        for tid in r.queue:
            d = self.roads.dist(r.home_node, self.task_node[tid]) * 2
            t += (d if math.isfinite(d) else 0.0) / r.speed + self.c.get('dwell_time', 2.0)
        return t

    def _reassign(self, tids, exclude, quiet=False):
        """Give tasks to other on-duty robots (premium first, premium robots first).  Returns leftovers."""
        left = []
        for tid in sorted(tids, key=lambda t: (not self.is_premium(t), t)):
            w = self.weight(tid)
            duty = [r for r in self.robots.values()
                    if r is not exclude and self._on_duty(r) and r.payload >= w]
            fallback = False
            if self.is_premium(tid):
                ded = [r for r in duty if r.dedicated]
                if ded:
                    duty = ded
                elif not self.premium_fallback:
                    duty = []
                else:
                    fallback = True
            if not duty:
                left.append(tid)
                self.task_state[tid] = 'pending'
                self.task_robot.pop(tid, None)
                if not quiet:
                    self.events.append('task %d waits: no robot on duty can take it right now' % tid)
                continue
            node = self.task_node[tid]
            best = min(duty, key=lambda r: self._load_est(r) + (
                self.roads.dist(r.home_node, node) * 2 / r.speed
                if math.isfinite(self.roads.dist(r.home_node, node)) else 1e9))
            best.queue.append(tid)
            self.task_state[tid] = 'assigned'
            old = self.task_robot.get(tid)
            self.task_robot[tid] = best.name
            self.resched += 1
            self.events.append('task %d rescheduled %s-> %s%s' % (
                tid, (old + ' ') if old else '', best.name,
                ' (premium fallback: no premium robot on duty)' if fallback else ''))
        return left

    # ---- priority helpers ----------------------------------------------------------
    def _rank(self, r):
        """Lower = higher priority: robots carrying premium work first, then robot priority."""
        return (0 if (r.active is not None and self.is_premium(r.active)) else 1, r.priority, r.idx)

    def _next_task(self, r):
        """Premium task first; otherwise the next one in the queue."""
        for t in r.queue:
            if self.is_premium(t):
                return t
        return r.queue[0]

    def _grant_departures(self, now):
        robots = list(self.robots.values())
        out = sum(1 for r in robots if r.state in ('moving', 'working', 'returning', 'unloading'))
        free = self.max_out - out
        if free <= 0:
            return set()
        if self.policy == 'robot_by_robot':
            cur = self.turn
            if cur is None or (not cur.queue and cur.state == 'idle'):
                waiting = [r for r in robots if r.queue and r.state == 'idle']
                if cur is not None:
                    waiting.sort(key=lambda r: ((r.idx - cur.idx - 1) % len(robots)))
                self.turn = cur = waiting[0] if waiting else None
            if cur is not None and cur.state == 'idle' and cur.queue and now >= cur.ready_at:
                return {cur.name}
            return set()
        ready = [r for r in robots if r.state == 'idle' and r.queue and not r.off_duty
                 and not r.hold and now >= r.ready_at]
        ready.sort(key=lambda r: (not self.is_premium(self._next_task(r)), r.priority, r.ready_at, r.idx))
        if self.c.get('premium_road_priority', True):
            # a normal robot must not take road that a ready premium robot needs
            prem = [r for r in ready if self.is_premium(self._next_task(r))]
            pk = set()
            for r in prem:
                pk |= self._route_keys(r, self._next_task(r))
            if self.run.get('algorithm') == 'svca_wcpga':
                # hybrid only: a loaded premium robot waiting for the road back keeps normal robots off it
                for r in robots:
                    if r.dedicated and r.state == 'working' and r.loaded is not None and r.waiting_logged:
                        pk |= self._route_keys_from(r.node, r.home_node)
            if pk:
                ready = [r for r in ready if self.is_premium(self._next_task(r))
                         or not (self._route_keys(r, self._next_task(r)) & pk)]
        return {r.name for r in ready[:free]}

    def _route_keys_from(self, node, dest):
        cache = self.__dict__.setdefault('_rkf', {})
        key = (node, dest)
        if key not in cache:
            _, nodes = self.roads.path(node, dest)
            cache[key] = self._keys(nodes) if nodes else set()
        return cache[key]

    def _route_keys(self, r, tid):
        """Road keys of the robot's route from base to the task (cached; A* route, no traffic)."""
        cache = self.__dict__.setdefault('_rk', {})
        key = (r.home_node, tid)
        if key not in cache:
            _, nodes = self.roads.path(r.home_node, self.task_node[tid])
            cache[key] = self._keys(nodes) if nodes else set()
        return cache[key]

    # ---- traffic control: whole-trip reservation ------------------------------------
    def _release_except(self, r, keep):
        for n in [n for n, o in self.owner.items() if o == r.name and n not in keep]:
            del self.owner[n]

    @staticmethod
    def _keys(nodes):
        """Reservation keys of a route: every road segment and every node on it."""
        k = {frozenset(p) for p in zip(nodes, nodes[1:])}
        k.update(nodes)
        return k

    def _reserve_route(self, r, start, dest):
        """Reserve all of start -> dest (A* route), or nothing. None = busy now, 'nopath' = impossible."""
        _, nodes = self.roads.path(start, dest)
        if nodes is None:
            return 'nopath'
        taken = {n for n, o in self.owner.items() if o != r.name}
        if self._keys(nodes) & taken:
            try:
                _, alt = self.roads.path_avoid(start, dest, taken)
            except Exception:
                alt = None
            if alt is None or (self._keys(alt) & taken):
                return None
            self.events.append('%s: shortest road busy - taking a detour' % r.name)
            nodes = alt
        for k in self._keys(nodes):
            self.owner[k] = r.name
        return nodes

    # ---- state machine --------------------------------------------------------------
    def _set_path(self, r, nodes, dest):
        r.nodes = list(nodes)
        r.path = self.roads.points(nodes)
        r.wp = 1 if len(nodes) > 1 else 0
        r.dest = dest
        r.blocked_since = None

    def _step(self, r, now):
        if r.state == 'charging':
            return (0.0, 0.0)
        if r.state == 'idle':
            if r.off_duty:
                self._start_charging(r)
                return (0.0, 0.0)
            if (not r.topping and r.dedicated and r.battery < 99.0
                    and self.run.get('algorithm') == 'svca_wcpga'):
                r.topping = True
                self.events.append('%s: topping up at base while waiting (%.0f%%)' % (r.name, r.battery))
            if r.queue and r.name in self._go:
                tid = self._next_task(r)
                need = self._trip_energy(r, tid)
                if r.battery - need < self.bat['reserve']:
                    self._set_off_duty(r, 'battery %.0f%% too low for task %d (needs %.1f%%, reserve %.0f%%)'
                                       % (r.battery, tid, need, self.bat['reserve']))
                    return (0.0, 0.0)
                res = self._reserve_route(r, r.home_node, self.task_node[tid])
                if res == 'nopath':
                    r.queue.remove(tid)
                    self.task_state[tid] = 'failed'
                elif res is None:
                    if not r.waiting_logged:
                        self.events.append('%s: road busy - waiting at base for task %d' % (
                            r.name, tid))
                        r.waiting_logged = True
                else:
                    r.waiting_logged = False
                    r.topping = False
                    r.queue.remove(tid)
                    self._set_path(r, res, self.task_node[tid])
                    r.active = tid
                    self.task_state[tid] = 'active'
                    self.task_robot[tid] = r.name
                    r.state = 'moving'
                    self.task_start[tid] = now
                    if self.t_first is None:
                        self.t_first = now
                    m = self.meta.get(tid, {})
                    self.rec[tid] = {'robot': r.name, 'accepted': now - self.t_first,
                                     'weight': m.get('weight', 0.0),
                                     'priority': 'premium' if m.get('premium') else 'normal',
                                     'battery_start': r.battery}
                    self.events.append('%s: leaving base for task %d' % (r.name, tid))
            return (0.0, 0.0)
        if r.state in ('moving', 'returning'):
            v, w, arrived = self._follow(r, now)
            if arrived:
                r.node = r.dest
                if r.state == 'moving':
                    r.state, r.dwell_until = 'working', now + self.c.get('dwell_time', 2.0)
                    self._release_except(r, self._keys(r.nodes[-2:]) | {r.home_node})
                else:
                    r.state = 'unloading'
                    r.dwell_until = now + self.c.get('dwell_time', 2.0)
                    self._release_except(r, {r.home_node})
                return (0.0, 0.0)
            return (v, w)
        if r.state == 'unloading':
            if now >= r.dwell_until:
                tid = r.loaded
                if tid is not None:
                    self.task_state[tid] = 'done'
                    t_acc = self.task_start.get(tid, now)
                    self.task_kpi[tid] = (t_acc - self.t0, now - t_acc)
                    self.return_kpi[tid] = (now, now - t_acc)
                    if tid in self.rec:
                        self.rec[tid]['done'] = now - self.t_first
                        self.rec[tid]['back'] = now - self.t_first
                        self.rec[tid]['task_time'] = now - t_acc
                        self.rec[tid]['round_trip'] = now - t_acc
                        self.rec[tid]['battery_end'] = r.battery
                    r.kg += self.weight(tid)
                    if self.is_premium(tid):
                        r.prem_done += 1
                    r.done += 1
                    self.events.append('%s: unloaded task %d at base' % (r.name, tid))
                r.loaded = None
                r.active = None
                r.state = 'idle'
                r.ready_at = now + self.c.get('wait_at_base', 3.0)
                self.owner[r.home_node] = r.name
                if r.off_duty:
                    self._start_charging(r)
            return (0.0, 0.0)
        if r.state == 'working':
            if now >= r.dwell_until:
                if r.active is not None and r.loaded is None:
                    tid = r.active
                    r.loaded = tid
                    r.last_tid = tid
                    if tid in self.rec:
                        self.rec[tid]['loaded'] = now - self.t_first
                    self.events.append('%s: loaded task %d, carrying the load back to the charging station' % (r.name, tid))
                res = self._reserve_route(r, r.node, r.home_node)
                if res is None or res == 'nopath':
                    if not r.waiting_logged:
                        self.events.append('%s: waiting for the road back to base' % r.name)
                        r.waiting_logged = True
                    return (0.0, 0.0)
                r.waiting_logged = False
                self._set_path(r, res, r.home_node)
                r.state = 'returning'
            return (0.0, 0.0)
        return (0.0, 0.0)

    # ---- road following with priority-based yielding --------------------------------
    def _follow(self, r, now):
        c = self.c
        x, y, yaw = r.pose
        while r.wp < len(r.path):
            tx, ty = r.path[r.wp]
            last = r.wp == len(r.path) - 1
            tol = c['goal_tolerance'] if last else c['waypoint_tolerance']
            if math.hypot(tx - x, ty - y) < tol:
                if last:
                    return 0.0, 0.0, True
                r.wp += 1
                self._release_except(r, self._keys(r.nodes[max(0, r.wp - 1):]) | {r.home_node})
            else:
                break
        if r.wp >= len(r.path):
            return 0.0, 0.0, True
        tx, ty = r.path[r.wp]
        dist = math.hypot(tx - x, ty - y)
        err = wrap(math.atan2(ty - y, tx - x) - yaw)
        w = max(-c['max_turn'], min(c['max_turn'], 2.5 * err))
        spd = min(r.speed, c['max_speed'])
        v = spd * max(0.0, math.cos(err)) ** 3 if abs(err) < 1.0 else 0.0
        if r.wp == len(r.path) - 1:
            v = min(v, max(0.12, 1.2 * dist))
        # --- physical backstop (lower rank = higher priority) -------------------------
        yielding, too_close, brake, blocker_held = False, False, False, False
        my_rank = self._rank(r)
        for o in self.robots.values():
            if o is r or o.pose is None:
                continue
            d = math.hypot(o.pose[0] - x, o.pose[1] - y)
            ahead = abs(wrap(math.atan2(o.pose[1] - y, o.pose[0] - x) - yaw))
            if now >= r.ignore_brake_until and d < c.get('brake_distance', 0.62) and ahead < 1.0:
                brake = True
                blocker_held = blocker_held or bool(o.hold)
            if now >= r.ignore_yield_until and self._rank(o) < my_rank and (
                    (d < c.get('yield_distance', 0.9) and ahead < 1.2) or d < 0.55):
                yielding = True
                blocker_held = blocker_held or bool(o.hold)
                too_close = too_close or (d < 0.7 and ahead < 1.2)
        if yielding or brake:
            # never "push through" a robot that is deliberately stopped
            if yielding:
                r.blocked_since = r.blocked_since or now
                if now - r.blocked_since > 6.0 and not blocker_held:
                    r.ignore_yield_until, r.blocked_since = now + 4.0, None
            else:
                r.brake_since = r.brake_since or now
                if now - r.brake_since > 6.0 and not blocker_held:   # two robots braking at each other
                    r.ignore_brake_until, r.brake_since = now + 3.0, None
            return (-0.2 if too_close else 0.0), 0.0, False
        r.blocked_since = r.brake_since = None
        return v, w, False

    # ---- KPIs --------------------------------------------------------------------------
    def task_rows(self):
        rows = []
        for tid in sorted(self.tasks):
            rc = self.rec.get(tid, {})
            m = self.meta.get(tid, {})
            rows.append({'id': tid, 'robot': rc.get('robot') or self.task_robot.get(tid),
                         'priority': rc.get('priority', 'premium' if m.get('premium') else 'normal'),
                         'weight': rc.get('weight', m.get('weight', 0.0)),
                         'state': self.task_state.get(tid, 'pending'),
                         'accepted': rc.get('accepted'), 'done': rc.get('done'),
                         'task_time': rc.get('task_time'), 'round_trip': rc.get('round_trip')})
        return rows

    def summary(self, now=None):
        rows = self.task_rows()
        done = [r for r in rows if r['state'] == 'done']
        end = self.t_last if self.t_last is not None else (
            (self._last_v if self._last_v is not None else 0.0))
        total = (end - self.t_first) if self.t_first is not None else 0.0

        def avg(xs):
            xs = [x for x in xs if x is not None]
            return sum(xs) / len(xs) if xs else None
        pr = {}
        for k in ('premium', 'normal'):
            sel = [r for r in rows if r['priority'] == k]
            sd = [r for r in sel if r['state'] == 'done']
            pr[k] = {'n': len(sel), 'avg_finish': avg(r['done'] for r in sd),
                     'avg_task_time': avg(r['task_time'] for r in sd),
                     'avg_round_trip': avg(r['round_trip'] for r in sd)}
        robots = {}
        for n, r in self.robots.items():
            robots[n] = {'role': r.role, 'priority': r.priority, 'payload': r.payload,
                         'speed': r.speed, 'tasks': r.done, 'prem_tasks': r.prem_done,
                         'kg': r.kg, 'distance': r.distance, 'busy': r.busy,
                         'util_pct': (100.0 * r.busy / total) if total > 0 else 0.0,
                         'battery': r.battery, 'min_battery': r.min_battery,
                         'charges': r.charges, 'charge_time': r.charge_time, 'energy': r.energy,
                         'coverage_pct': self.coverage.percent(n) if self.coverage else 0.0}
        return {'run_id': self.run['id'], 'algorithm': self.run['algorithm'],
                'label': self.run['label'] or self.run['algorithm'] or '-',
                'n_tasks': len(rows), 'n_done': len(done),
                'n_failed': sum(1 for r in rows if r['state'] == 'failed'),
                'n_cancelled': sum(1 for r in rows if r['state'] == 'cancelled'),
                'total_time': total if self.t_first is not None else None,
                'total_distance': sum(r.distance for r in self.robots.values()),
                'avg_task_time': avg(r['task_time'] for r in done),
                'avg_round_trip': avg(r['round_trip'] for r in done),
                'coverage_pct': self.coverage.percent() if self.coverage else 0.0,
                'rescheduled': self.resched, 'battery_cfg': dict(self.bat),
                'priority': pr, 'robots': robots, 'finished': self.run_closed}

    # ---- status for RViz / allocator / panel ------------------------------------------
    def status(self, now):
        tasks = {}
        for t, p in self.tasks.items():
            m = self.meta.get(t, {})
            tasks[str(t)] = {'state': self.task_state.get(t, 'pending'),
                             'robot': self.task_robot.get(t), 'x': p[0], 'y': p[1],
                             'weight': m.get('weight', 0.0),
                             'priority': 'premium' if m.get('premium') else 'normal'}
        robots = {}
        for r in self.robots.values():
            route = []
            if r.pose is not None and r.state in ('moving', 'returning') and r.path:
                route = [[round(r.pose[0], 2), round(r.pose[1], 2)]] + \
                    [[round(p[0], 2), round(p[1], 2)] for p in r.path[r.wp:]]
            robots[r.name] = {
                'state': r.state, 'active': r.active, 'queue': list(r.queue),
                'done': r.done, 'total': r.done + len(r.queue) + (1 if r.active else 0),
                'route': route, 'speed': r.speed, 'payload': r.payload, 'priority': r.priority,
                'role': r.role, 'battery': round(r.battery, 1), 'hold': r.hold,
                'off_duty': r.off_duty}
        n_done = sum(1 for s in self.task_state.values() if s == 'done')
        busy = bool(self.started and (
            any(v in ('assigned', 'active') for v in self.task_state.values())
            or not self.at_base()))
        holds = [r.hold for r in self.robots.values()]
        return {'time': now, 'seq': self.seq, 'n_done': n_done, 'n_tasks': len(self.tasks),
                'tasks': tasks, 'robots': robots, 'alloc': self.alloc_info,
                'paused': any(h == 'paused' for h in holds), 'estop': any(h == 'estop' for h in holds),
                'run_active': busy, 'run': dict(self.run), 'kpi': self.summary(),
                'pool': list(self.pool)}

    def all_done(self):
        return bool(self.task_state) and all(
            s in TERMINAL for s in self.task_state.values()) and self.at_base()
