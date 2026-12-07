"""KPI summary text (pure python): the block printed to the terminal when a run is complete."""


def _f(v, nd=1):
    return '-' if v is None else ('%.*f' % (nd, v))


def format_report(s, rows):
    """s: FleetCore.summary()   rows: FleetCore.task_rows()"""
    L = []
    W = 124
    bar = '=' * W
    bc = s.get('battery_cfg', {})
    L.append(bar)
    L.append('MISSION KPI  |  run #%s  |  allocation: %s  |  path planner: A*' % (s['run_id'], s['label']))
    L.append(bar)
    L.append('tasks %d  (done %d, failed %d, cancelled %d)   total time %s s (first start -> last robot home)'
             % (s['n_tasks'], s['n_done'], s['n_failed'], s['n_cancelled'], _f(s['total_time'])))
    L.append('total distance %s m   avg task time %s s   avg round trip %s s   AREA COVERAGE %s %%   '
             'tasks rescheduled (battery) %d'
             % (_f(s['total_distance']), _f(s['avg_task_time']), _f(s['avg_round_trip']),
                _f(s['coverage_pct'], 2), s.get('rescheduled', 0)))
    for k in ('premium', 'normal'):
        p = s['priority'][k]
        L.append('  %-8s tasks %-3d avg finish time %7s s   avg task time %6s s   avg round trip %6s s'
                 % (k, p['n'], _f(p['avg_finish']), _f(p['avg_task_time']), _f(p['avg_round_trip'])))
    L.append('-' * W)
    L.append('ROBOTS   (workload = payload; priority 1 = highest; PREMIUM robots carry all premium tasks)')
    L.append('%-7s %-8s %4s %8s %9s %11s %8s %9s %9s %6s %7s %6s %4s %7s' % (
        'robot', 'role', 'prio', 'workload', 'speed', 'tasks(P/N)', 'kg moved', 'dist (m)', 'busy (s)',
        'util%', 'batt %', 'min %', 'chg', 'cover%'))
    for n, r in s['robots'].items():
        L.append('%-7s %-8s %4d %6.0f kg %5.2f m/s %5d (%d/%d) %8.1f %9.1f %9.1f %6.1f %7.1f %6.1f %4d %7.2f' % (
            n, r['role'].upper(), r['priority'], r['payload'], r['speed'], r['tasks'], r['prem_tasks'],
            r['tasks'] - r['prem_tasks'], r['kg'], r['distance'], r['busy'], r['util_pct'],
            r['battery'], r['min_battery'], r['charges'], r['coverage_pct']))
    if bc:
        L.append('battery rule: below %.0f%% -> off duty, tasks rescheduled, charge at base to %.0f%% '
                 '(all robots low -> only %d charge at once); reserve %.0f%%'
                 % (bc.get('low', 30), bc.get('resume', 75), bc.get('all_low_charge', 2),
                    bc.get('reserve', 5)))
    L.append('-' * W)
    L.append('%-5s %-8s %-8s %5s %10s %10s %10s %11s' % (
        'task', 'robot', 'priority', 'kg', 'accepted', 'finished', 'task (s)', 'round trip'))
    for r in rows:
        L.append('%-5s %-8s %-8s %5.0f %9ss %9ss %10s %11s' % (
            'T%d' % r['id'], r['robot'] or '-', r['priority'], r['weight'], _f(r['accepted']),
            _f(r['done']), _f(r['task_time']), _f(r['round_trip'])))
    L.append(bar)
    return '\n'.join(L)


def battery_line(status_robots):
    """One-line battery overview for the periodic terminal log."""
    bits = []
    for n, r in sorted(status_robots.items()):
        tag = r['state']
        if r.get('hold'):
            tag = r['hold'].upper()
        elif r.get('off_duty') and tag != 'charging':
            tag = 'off duty'
        bits.append('%s %3.0f%% (%s)' % (n, r.get('battery', 0.0), tag))
    return 'BATTERY | ' + ' | '.join(bits)
