"""Pure-python helpers for the control panel (no Tk, no ROS -> unit-testable)."""
import json, os, time

ALGOS = [
    ('SVCA + WCPGA',     'svca_wcpga'),
    ('OPTICS + NSGA-II', 'optics_nsga2'),
    ('GA + PSO',         'ga_pso'),
    ('WCPGA + OPTICS',   'our_hybrid'),
    ('MAPPO',            'mappo'),
]
ALGO_KEY   = dict(ALGOS)
ALGO_LABEL = {v: k for k, v in ALGOS}
HISTORY_FILE = os.path.expanduser('~/.warehouse_fleet_runs.json')


def build_start(algo_label, use_normal, lo, hi, premium_ids, max_id):
    if algo_label not in ALGO_KEY:
        return None, 'choose an algorithm'
    normal = None
    if use_normal:
        try: lo, hi = int(lo), int(hi)
        except (TypeError, ValueError): return None, 'normal task range must be whole numbers'
        if lo < 1 or hi < lo: return None, 'normal task range is empty'
        normal = {'lo': lo, 'hi': min(hi, max_id)}
    prem = sorted(int(t) for t in premium_ids)
    if normal is None and not prem:
        return None, 'select normal tasks and/or at least one premium task'
    return {'cmd': 'start', 'algorithm': ALGO_KEY[algo_label], 'normal': normal, 'premium': prem}, ''


def describe_start(cmd):
    bits = []
    if cmd.get('normal'): bits.append('normal T%d-T%d' % (cmd['normal']['lo'], cmd['normal']['hi']))
    if cmd.get('premium'): bits.append('%d premium task%s' % (len(cmd['premium']), 's' if len(cmd['premium'])!=1 else ''))
    verb = {'start':'START','add_premium':'ADD PREMIUM','benchmark':'Benchmark'}.get(cmd['cmd'], cmd['cmd'])
    return '%s  |  %s  |  %s' % (verb, ALGO_LABEL[cmd['algorithm']], ' + '.join(bits))


def robot_command(cmd, checked, all_names):
    d = {'cmd': cmd}
    if checked and set(checked) != set(all_names): d['robots'] = sorted(checked)
    return d


def premium_entries(tasks):
    return [(t['id'], 'T%-3d  %.0f kg' % (t['id'], t.get('weight_kg', 1)))
            for t in sorted(tasks, key=lambda t: t['id']) if t.get('priority') == 'premium']


def headline(st):
    if not st: return 'WAITING  for task_manager ...', '#e67e22', 'guard: no status yet'
    rob = st.get('robots', {})
    held = {n: r['hold'] for n, r in rob.items() if r.get('hold')}
    chg  = sorted(n for n, r in rob.items() if r.get('state') == 'charging')
    if held and len(held) == len(rob) and rob:
        kind = 'EMERGENCY STOP' if any(h == 'estop' for h in held.values()) else 'PAUSED'
        col  = '#c0392b' if kind != 'PAUSED' else '#e67e22'
        return kind + ' - all robots', col, 'guard: all robots held'
    if held:
        names = ', '.join('%s [%s]' % (n, 'STOP' if h=='estop' else 'pause') for n,h in sorted(held.items()))
        return 'HELD: ' + names, '#c0392b', 'guard: %d/%d robots held' % (len(held),len(rob))
    guard = 'guard: clear' + (' | charging: '+', '.join(chg) if chg else '')
    if st.get('run_active'):
        return 'RUNNING  %d / %d tasks done' % (st.get('n_done',0), st.get('n_tasks',0)), '#27ae60', guard
    return 'SYSTEM READY', '#27ae60', guard


def current_task(st):
    if not st or not st.get('robots'): return 'No active task'
    bits = ['R%s -> T%s' % (n[-1], r['active']) for n, r in sorted(st['robots'].items()) if r.get('active') is not None]
    if bits: return '  |  '.join(bits)
    return 'No active task' + (' - last run finished' if (st.get('kpi') or {}).get('finished') else '')


def robot_rows(st):
    rows = []
    for n, r in sorted((st or {}).get('robots', {}).items()):
        state = r.get('state','')
        if r.get('hold'):     state += ' / ' + ('STOP' if r['hold']=='estop' else 'paused')
        elif r.get('off_duty') and state != 'charging': state += ' / off duty'
        rows.append((n, r.get('role','').upper(), r.get('priority',''), '%.0f kg'%r.get('payload',0),
                     '%.2f m/s'%r.get('speed',0), '%.0f %%'%r.get('battery',0), state,
                     ('T%s'%r['active']) if r.get('active') is not None else '-', len(r.get('queue',[]))))
    return rows


def robot_check_text(name, r):
    if not r: return name
    tag = r.get('state','')
    if   r.get('hold'):    tag = 'STOP' if r['hold']=='estop' else 'paused'
    elif r.get('off_duty'): tag = 'off duty'
    return '%s  %.0f%%  %s' % (name, r.get('battery',0), tag)


def battery_bar(pct):
    """Return (fill 0-10, colour) for a simple 10-block bar."""
    n   = max(0, min(10, round(pct/10)))
    col = '#27ae60' if pct > 50 else ('#e67e22' if pct > 25 else '#c0392b')
    return n, col


def performance_lines(k):
    if not k or not k.get('n_tasks'): return ['No run yet.']
    def f(v, nd=1): return '-' if v is None else '%.*f' % (nd, v)
    st = 'finished' if k.get('finished') else 'running'
    L = [
        'Algorithm: %s  |  Status: %s' % (k.get('label','-'), st),
        'Tasks: %d done / %d   (failed %d, cancelled %d)   rescheduled (battery): %d' % (
            k['n_done'], k['n_tasks'], k['n_failed'], k['n_cancelled'], k.get('rescheduled',0)),
        'Total time: %s s     Total distance: %s m' % (f(k.get('total_time')), f(k.get('total_distance'))),
        'Avg task: %s s     Avg round trip: %s s' % (f(k.get('avg_task_time')), f(k.get('avg_round_trip'))),
        'AREA COVERAGE: %s %%' % f(k.get('coverage_pct'),2),
    ]
    for p_ in ('premium','normal'):
        q = k['priority'][p_]
        L.append('%s: %d tasks   avg finish %s s   avg task %s s' % (
            p_.capitalize(), q['n'], f(q['avg_finish']), f(q['avg_task_time'])))
    for n, r in k['robots'].items():
        L.append('%s %s P%d %.0fkg %.2fm/s: %d tasks (%dP), %.0fm, batt %.0f%% (min %.0f%%, %d chg)' % (
            n, r.get('role','')[:4].upper(), r.get('priority',0), r['payload'], r['speed'],
            r['tasks'], r.get('prem_tasks',0), r['distance'], r.get('battery',0),
            r.get('min_battery',0), r.get('charges',0)))
    return L


def task_rows(st):
    rows = []
    for tid, t in (st or {}).get('tasks',{}).items():
        rows.append((int(tid),'%.0f'%t.get('weight',0),t.get('priority','normal'),
                     t.get('robot') or '-', t.get('state','pending')))
    return sorted(rows)


def history_entry(k):
    return {'time': time.strftime('%Y%m%d_%H%M%S'), 'run': k.get('run_id'),
            'algorithm': k.get('label'), 'tasks': k.get('n_tasks'), 'done': k.get('n_done'),
            'status': 'success' if k.get('n_done')==k.get('n_tasks') else 'incomplete',
            'total_time': round(k.get('total_time') or 0.0,1),
            'distance': round(k.get('total_distance') or 0.0,1),
            'coverage': round(k.get('coverage_pct') or 0.0,2)}


def load_history(path=HISTORY_FILE):
    try:
        with open(path) as f: return json.load(f)
    except (OSError, ValueError): return []


def save_history(h, path=HISTORY_FILE):
    try:
        with open(path,'w') as f: json.dump(h[-200:], f)
    except OSError: pass


def history_text(e):
    return '%s  run %-3s  %-28s  %3s tasks  %-10s  %7.1f s  %8.1f m  cover %5.2f%%' % (
        e['time'], e['run'], e['algorithm'], e['tasks'], e['status'],
        e['total_time'], e['distance'], e['coverage'])


def benchmark_rows(res):
    rows = []
    for r in res.get('rows',[]):
        mark = ''
        if r['label']==res.get('best_score'): mark += '  best'
        rows.append((r['label']+mark,'%.1f'%r['runtime_ms'],'%.1f'%r['makespan'],
                     '%.1f'%r['total'],'%.1f'%r['premium_mean'],'%.3f'%r['cv'],'%.1f'%r['score']))
    return rows
