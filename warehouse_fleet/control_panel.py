"""Warehouse Fleet Control Panel v3 - redesigned dark-sidebar UI.

Layout: left sidebar (system status, robot control, algorithm selector, task range) +
        right main area (tabbed: Mission | Robots | Tasks | History | Benchmark).
Colours: dark slate sidebar (#1e2a38), white main area, teal accent (#0e8c8c).
Run:  python3 -m warehouse_fleet.control_panel
"""
import json
import threading
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from warehouse_fleet import panel_logic as pl

# -- palette -------------------------------------------------------------------
BG_DARK   = '#1e2a38'   # sidebar
BG_MID    = '#28394d'   # sidebar section header
BG_LIGHT  = '#f4f6f8'   # main area
ACCENT    = '#0e8c8c'   # teal
ACCENT2   = '#e74c3c'   # red (emergency)
ACCENT3   = '#e67e22'   # amber (pause/warning)
ACCENT4   = '#27ae60'   # green (running/ok)
TEXT_DARK = '#ecf0f1'   # sidebar text
TEXT_MAIN = '#1a2533'   # main text
CARD_BG   = '#ffffff'
SEP       = '#d0dae5'


# -- ROS node -----------------------------------------------------------------
class PanelNode(Node):
    def __init__(self):
        super().__init__('control_panel')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.cmd_pub = self.create_publisher(String, '/fleet_command', 10)
        self.status, self.bench, self.alloc = {}, None, {}
        self.create_subscription(String, '/task_status',       self._on_status, 10)
        self.create_subscription(String, '/benchmark_result',  self._on_bench,  latched)
        self.create_subscription(String, '/task_allocation',   self._on_alloc,  latched)

    def _on_status(self, m): self.status = json.loads(m.data)
    def _on_bench(self,  m): self.bench  = json.loads(m.data)
    def _on_alloc(self,  m): self.alloc  = json.loads(m.data)
    def send(self, d):       self.cmd_pub.publish(String(data=json.dumps(d)))


# -- layout helpers ------------------------------------------------------------
def _load_layout():
    try:
        from warehouse_fleet.config import load_config
        cfg = load_config()
        return ([r['name'] for r in cfg['robots']], pl.premium_entries(cfg['tasks']),
                max(t['id'] for t in cfg['tasks']))
    except Exception:
        return ['robot%d' % i for i in range(1, 6)], [], 50


def _sep(parent, **kw):
    tk.Frame(parent, height=1, bg=SEP).pack(fill='x', pady=4, **kw)


def _label(parent, text, fg=TEXT_DARK, bg=BG_DARK, size=10, bold=False, **kw):
    f = ('Helvetica', size, 'bold' if bold else 'normal')
    return tk.Label(parent, text=text, fg=fg, bg=bg, font=f, **kw)


def _section(parent, title):
    """Dark section header in the sidebar."""
    tk.Frame(parent, bg=BG_MID, height=28).pack(fill='x', pady=(8,0))
    _label(parent, '  ' + title, bg=BG_MID, bold=True, size=9).place(in_=parent.winfo_children()[-1],
        relx=0, rely=0, relwidth=1, relheight=1)
    # simpler: just pack
    f = tk.Frame(parent, bg=BG_MID)
    f.pack(fill='x', pady=(2,0))
    _label(f, title, bg=BG_MID, bold=True, size=9).pack(anchor='w', padx=8, pady=3)
    return f


def _card(parent, **kw):
    f = tk.Frame(parent, bg=CARD_BG, relief='flat', bd=0,
                 highlightbackground=SEP, highlightthickness=1)
    f.pack(fill='x', padx=10, pady=4, **kw)
    return f


def _btn(parent, text, cmd, bg=ACCENT, fg='white', size=10, bold=False, **kw):
    f = ('Helvetica', size, 'bold' if bold else 'normal')
    b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, font=f,
                  relief='flat', activebackground=bg, activeforeground=fg,
                  cursor='hand2', bd=0, padx=8, pady=4, **kw)
    b.bind('<Enter>', lambda e: b.config(bg=_lighten(bg)))
    b.bind('<Leave>', lambda e: b.config(bg=bg))
    return b


def _lighten(hex_col, amt=20):
    r=int(hex_col[1:3],16); g=int(hex_col[3:5],16); b=int(hex_col[5:7],16)
    return '#%02x%02x%02x' % (min(255,r+amt),min(255,g+amt),min(255,b+amt))


def _tree(parent, cols, widths, height=8):
    style = ttk.Style()
    style.configure('Fleet.Treeview', rowheight=24, font=('Helvetica',9),
                    background=CARD_BG, fieldbackground=CARD_BG, foreground=TEXT_MAIN)
    style.configure('Fleet.Treeview.Heading', font=('Helvetica',9,'bold'),
                    background=BG_LIGHT, foreground=TEXT_MAIN)
    style.layout('Fleet.Treeview', [('Fleet.Treeview.treearea',{'sticky':'nswe'})])
    tv = ttk.Treeview(parent, columns=cols, show='headings', height=height, style='Fleet.Treeview')
    for c, w in zip(cols, widths):
        tv.heading(c, text=c); tv.column(c, width=w, anchor='w')
    sb = ttk.Scrollbar(parent, orient='vertical', command=tv.yview)
    tv.configure(yscrollcommand=sb.set)
    tv.pack(side='left', fill='both', expand=True)
    sb.pack(side='right', fill='y')
    # row tag colours
    tv.tag_configure('premium', foreground='#8a4f00', font=('Helvetica',9,'bold'))
    tv.tag_configure('done',    foreground=ACCENT4)
    tv.tag_configure('charging',foreground=ACCENT3)
    tv.tag_configure('hold',    foreground=ACCENT2)
    return tv


# -- main app ------------------------------------------------------------------
class App:
    def __init__(self, node):
        self.node = node
        self.robot_names, self.prem, self.max_id = _load_layout()
        self.history = pl.load_history()
        self._saved_run = self._bench_seen = None

        root = self.root = tk.Tk()
        root.title('Warehouse Fleet Control')
        root.configure(bg=BG_DARK)
        root.geometry('1060x760')
        root.minsize(900, 680)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        # -- sidebar ----------------------------------------------------------
        sb = self.sb = tk.Frame(root, bg=BG_DARK, width=260)
        sb.pack(side='left', fill='y')
        sb.pack_propagate(False)

        # title
        tk.Frame(sb, bg=ACCENT, height=4).pack(fill='x')
        _label(sb, 'Warehouse Fleet', size=14, bold=True).pack(pady=(10,0), anchor='w', padx=12)
        _label(sb, 'Multi-Robot Control Panel', size=8, fg='#7f8c8d').pack(anchor='w', padx=12)
        _sep(sb)

        # status
        self._build_status(sb)
        _sep(sb)

        # robot control
        self._build_robot_ctrl(sb)
        _sep(sb)

        # algorithm
        self._build_algo(sb)
        _sep(sb)

        # task selection
        self._build_tasks(sb)
        _sep(sb)

        # action buttons
        self._build_actions(sb)

        # feedback label
        self.msg = _label(sb, '', fg='#bdc3c7', size=8, wraplength=240)
        self.msg.pack(anchor='w', padx=10, pady=4)

        # -- main panel -------------------------------------------------------
        main = tk.Frame(root, bg=BG_LIGHT)
        main.pack(side='left', fill='both', expand=True)
        self._build_main(main)

        root.after(500, self.refresh)

    # -- sidebar sections -----------------------------------------------------

    def _build_status(self, sb):
        _label(sb, '* STATUS', size=8, bold=True, fg='#95a5a6').pack(anchor='w', padx=12, pady=(4,2))
        self.head = _label(sb, 'WAITING...', size=11, bold=True, fg=ACCENT3)
        self.head.pack(anchor='w', padx=12)
        self.guard = _label(sb, 'guard: -', size=8, fg='#7f8c8d')
        self.guard.pack(anchor='w', padx=12, pady=(0,4))
        self.curtask = _label(sb, 'No active task', size=8, fg='#bdc3c7', wraplength=240)
        self.curtask.pack(anchor='w', padx=12)

    def _build_robot_ctrl(self, sb):
        _label(sb, '* ROBOT CONTROL', size=8, bold=True, fg='#95a5a6').pack(anchor='w', padx=12, pady=(4,2))
        _label(sb, 'Tick robots to apply STOP / PAUSE / RESUME', size=7, fg='#7f8c8d').pack(anchor='w', padx=12)
        self.rvars, self.rlabels, self.rbars = {}, {}, {}
        for n in self.robot_names:
            row = tk.Frame(sb, bg=BG_DARK); row.pack(fill='x', padx=10, pady=1)
            v = tk.BooleanVar(value=True)
            cb = tk.Checkbutton(row, variable=v, bg=BG_DARK, fg=TEXT_DARK,
                                selectcolor=BG_MID, activebackground=BG_DARK,
                                font=('Helvetica',8), cursor='hand2')
            cb.pack(side='left')
            lbl = _label(row, n, size=8, fg=TEXT_DARK)
            lbl.pack(side='left')
            # battery bar (10 blocks)
            bar_f = tk.Frame(row, bg=BG_DARK); bar_f.pack(side='right', padx=4)
            blocks = []
            for _ in range(10):
                b = tk.Frame(bar_f, width=7, height=10, bg=BG_MID); b.pack(side='left', padx=0)
                blocks.append(b)
            pct_lbl = _label(row, '-%', size=7, fg='#7f8c8d'); pct_lbl.pack(side='right')
            self.rvars[n], self.rlabels[n], self.rbars[n] = v, (lbl, pct_lbl), blocks
        sel_row = tk.Frame(sb, bg=BG_DARK); sel_row.pack(anchor='w', padx=10, pady=2)
        tk.Button(sel_row, text='All', command=lambda: self._tick_all(True),
                  bg=BG_MID, fg=TEXT_DARK, font=('Helvetica',7), relief='flat', cursor='hand2').pack(side='left')
        tk.Button(sel_row, text='None', command=lambda: self._tick_all(False),
                  bg=BG_MID, fg=TEXT_DARK, font=('Helvetica',7), relief='flat', cursor='hand2', padx=4).pack(side='left',padx=3)
        # stop / pause / resume
        btn_row = tk.Frame(sb, bg=BG_DARK); btn_row.pack(fill='x', padx=10, pady=3)
        _btn(btn_row, 'STOP', lambda: self.robot_cmd('estop'),
             bg=ACCENT2, bold=True, size=9).pack(side='left', expand=True, fill='x')
        _btn(btn_row, 'PAUSE', lambda: self.robot_cmd('pause'),
             bg=ACCENT3, size=9).pack(side='left', padx=3)
        _btn(btn_row, 'RESUME', lambda: self.robot_cmd('resume'),
             bg=ACCENT4, size=9).pack(side='left', expand=True, fill='x')

    def _build_algo(self, sb):
        _label(sb, '* ALGORITHM', size=8, bold=True, fg='#95a5a6').pack(anchor='w', padx=12, pady=(4,2))
        self.algo = ttk.Combobox(sb, values=[a for a, _ in pl.ALGOS], state='readonly',
                                 font=('Helvetica',8))
        self.algo.set(pl.ALGOS[-1][0])
        style = ttk.Style(); style.configure('TCombobox', fieldbackground=BG_MID, background=BG_MID)
        self.algo.pack(fill='x', padx=10, pady=2)
        _label(sb, 'Path planner: A* (fixed)', size=7, fg='#7f8c8d').pack(anchor='w', padx=12)

    def _build_tasks(self, sb):
        _label(sb, '* TASK SELECTION', size=8, bold=True, fg='#95a5a6').pack(anchor='w', padx=12, pady=(4,2))
        self.use_normal = tk.BooleanVar(value=True)
        nrow = tk.Frame(sb, bg=BG_DARK); nrow.pack(fill='x', padx=10)
        tk.Checkbutton(nrow, text='Normal tasks', variable=self.use_normal,
                       bg=BG_DARK, fg=TEXT_DARK, selectcolor=BG_MID,
                       activebackground=BG_DARK, font=('Helvetica',8)).pack(side='left')
        rrow = tk.Frame(sb, bg=BG_DARK); rrow.pack(fill='x', padx=10, pady=2)
        _label(rrow, 'T', size=8).pack(side='left')
        self.lo = tk.Spinbox(rrow, from_=1, to=self.max_id, width=4, font=('Helvetica',8),
                             bg=BG_MID, fg=TEXT_DARK, buttonbackground=BG_MID, relief='flat')
        self.lo.delete(0,'end'); self.lo.insert(0,'1'); self.lo.pack(side='left', padx=2)
        _label(rrow, 'to T', size=8).pack(side='left')
        self.hi = tk.Spinbox(rrow, from_=1, to=self.max_id, width=4, font=('Helvetica',8),
                             bg=BG_MID, fg=TEXT_DARK, buttonbackground=BG_MID, relief='flat')
        self.hi.delete(0,'end'); self.hi.insert(0,str(self.max_id)); self.hi.pack(side='left', padx=2)
        _label(sb, 'Premium tasks (robot1 & robot2 only):', size=7, fg='#7f8c8d').pack(anchor='w', padx=12)
        pf = tk.Frame(sb, bg=BG_DARK); pf.pack(fill='x', padx=10, pady=2)
        self.plist = tk.Listbox(pf, selectmode='multiple', exportselection=False, height=4,
                                bg=BG_MID, fg=TEXT_DARK, font=('Helvetica',8),
                                selectbackground=ACCENT, relief='flat', bd=0)
        psb = ttk.Scrollbar(pf, orient='vertical', command=self.plist.yview)
        self.plist.configure(yscrollcommand=psb.set)
        self.plist.pack(side='left', fill='both', expand=True)
        psb.pack(side='right', fill='y')
        for _tid, txt in self.prem: self.plist.insert('end', txt)
        self.plist.selection_set(0, 'end')
        pb_row = tk.Frame(sb, bg=BG_DARK); pb_row.pack(fill='x', padx=10, pady=1)
        tk.Button(pb_row, text='All', command=lambda: self.plist.selection_set(0,'end'),
                  bg=BG_MID, fg=TEXT_DARK, font=('Helvetica',7), relief='flat', cursor='hand2').pack(side='left')
        tk.Button(pb_row, text='Clear', command=lambda: self.plist.selection_clear(0,'end'),
                  bg=BG_MID, fg=TEXT_DARK, font=('Helvetica',7), relief='flat', cursor='hand2', padx=4).pack(side='left',padx=3)
        _btn(pb_row, '+ ADD PREMIUM live', self.add_premium,
             bg=BG_MID, fg=TEXT_DARK, size=7).pack(side='right')

    def _build_actions(self, sb):
        _btn(sb, 'START', self.start, bg=ACCENT4, bold=True, size=13
             ).pack(fill='x', padx=10, pady=(4,2), ipady=6)
        row = tk.Frame(sb, bg=BG_DARK); row.pack(fill='x', padx=10, pady=2)
        _btn(row, 'EMERGENCY STOP', lambda: self.node.send({'cmd':'estop'}),
             bg=ACCENT2, bold=True, size=9).pack(side='left', expand=True, fill='x', ipady=4)
        row2 = tk.Frame(sb, bg=BG_DARK); row2.pack(fill='x', padx=10, pady=1)
        _btn(row2, 'ABORT RUN', lambda: self.node.send({'cmd':'abort'}),
             bg=BG_MID, fg='#e74c3c', size=8).pack(side='left', expand=True, fill='x')
        _btn(row2, 'BENCHMARK', self.benchmark,
             bg=BG_MID, fg=TEXT_DARK, size=8).pack(side='left', expand=True, fill='x', padx=(4,0))

    # -- main tabbed area -----------------------------------------------------

    def _build_main(self, main):
        # top info bar
        info_bar = tk.Frame(main, bg=CARD_BG, height=60)
        info_bar.pack(fill='x', padx=0, pady=0)
        info_bar.pack_propagate(False)
        self.mission_label = tk.Label(info_bar, text='Mission performance will appear here.',
                                      font=('Helvetica',9), fg=TEXT_MAIN, bg=CARD_BG,
                                      justify='left', anchor='w')
        self.mission_label.pack(fill='both', expand=True, padx=12, pady=4)
        tk.Frame(main, bg=SEP, height=1).pack(fill='x')

        nb = ttk.Notebook(main)
        style = ttk.Style()
        style.configure('TNotebook', background=BG_LIGHT, borderwidth=0)
        style.configure('TNotebook.Tab', font=('Helvetica',9,'bold'), padding=[12,5])
        nb.pack(fill='both', expand=True, padx=0, pady=0)

        # Mission tab
        t0 = tk.Frame(nb, bg=BG_LIGHT); nb.add(t0, text='  Mission  ')
        self.perf_text = tk.Text(t0, font=('Courier',9), fg=TEXT_MAIN, bg=CARD_BG,
                                 relief='flat', state='disabled', wrap='none', bd=0)
        self.perf_text.pack(fill='both', expand=True, padx=10, pady=8)

        # Robots tab
        t1 = tk.Frame(nb, bg=BG_LIGHT); nb.add(t1, text='  Robots  ')
        cols = ('robot','role','prio','workload','speed','battery','state','task','queue')
        widths = (70,70,40,65,65,60,130,50,50)
        self.robots_tv = _tree(t1, cols, widths, height=12)

        # Tasks tab
        t2 = tk.Frame(nb, bg=BG_LIGHT); nb.add(t2, text='  Tasks  ')
        self.tasks_tv = _tree(t2, ('task','kg','priority','robot','state'), (65,50,80,90,95), height=18)

        # History tab
        t3 = tk.Frame(nb, bg=BG_LIGHT); nb.add(t3, text='  History  ')
        self.runs = tk.Listbox(t3, font=('Courier',8), fg=TEXT_MAIN, bg=CARD_BG,
                               relief='flat', bd=0, selectbackground=ACCENT)
        rscroll = ttk.Scrollbar(t3, orient='vertical', command=self.runs.yview)
        self.runs.configure(yscrollcommand=rscroll.set)
        self.runs.pack(side='left', fill='both', expand=True, padx=(10,0), pady=8)
        rscroll.pack(side='right', fill='y', pady=8)
        for e in self.history: self.runs.insert('end', pl.history_text(e))

        # Benchmark tab
        t4 = tk.Frame(nb, bg=BG_LIGHT); nb.add(t4, text='  Benchmark  ')
        cols_b = ('algorithm','ms','makespan','total','prem','cv','score')
        widths_b = (200,65,75,65,60,55,65)
        self.bench_tv = _tree(t4, cols_b, widths_b, height=8)
        _label(t4, 'Press BENCHMARK in the sidebar to compare the 5 algorithms in the comparison table on the selected tasks.',
               fg='#7f8c8d', bg=BG_LIGHT, size=8).pack(pady=4)

    # -- helpers --------------------------------------------------------------

    def _tick_all(self, on):
        for v in self.rvars.values(): v.set(on)

    def _premium_ids(self):
        return [self.prem[i][0] for i in self.plist.curselection()]

    def _form(self):
        return pl.build_start(self.algo.get(), self.use_normal.get(), self.lo.get(),
                              self.hi.get(), self._premium_ids(), self.max_id)

    def robot_cmd(self, cmd):
        checked = [n for n, v in self.rvars.items() if v.get()]
        if not checked: self._msg('Tick at least one robot first.', err=True); return
        self.node.send(pl.robot_command(cmd, checked, self.robot_names))
        who = 'all robots' if len(checked)==len(self.robot_names) else ', '.join(checked)
        self._msg('%s -> %s' % (cmd.upper(), who))

    def start(self):
        cmd, err = self._form()
        if err: self._msg(err, err=True); return
        self.node.send(cmd); self._msg(pl.describe_start(cmd))

    def add_premium(self):
        ids = self._premium_ids()
        if not ids: self._msg('Tick premium tasks first.', err=True); return
        cmd = {'cmd':'add_premium','algorithm':pl.ALGO_KEY[self.algo.get()],'premium':ids,'normal':None}
        self.node.send(cmd); self._msg(pl.describe_start(cmd))

    def benchmark(self):
        cmd, err = self._form()
        if err: self._msg(err, err=True); return
        cmd['cmd'] = 'benchmark'; self.node.send(cmd)
        self._msg('Benchmark running on all 5 algorithms ...')

    def _msg(self, text, err=False):
        self.msg.config(text=text, fg=('#e74c3c' if err else '#bdc3c7'))

    # -- refresh loop ---------------------------------------------------------

    def refresh(self):
        st = self.node.status

        # sidebar status
        text, colour, guard = pl.headline(st)
        self.head.config(text=text, fg=colour)
        self.guard.config(text=guard)
        self.curtask.config(text=pl.current_task(st))

        # robot battery bars + labels
        rob = (st or {}).get('robots', {})
        for n in self.robot_names:
            r = rob.get(n, {}); pct = r.get('battery', 0.0)
            fill, col = pl.battery_bar(pct)
            for k, blk in enumerate(self.rbars[n]):
                blk.config(bg=col if k < fill else BG_MID)
            lbl, pct_lbl = self.rlabels[n]
            state = r.get('state',''); hold = r.get('hold')
            tag = ('!!' if hold=='estop' else 'PAUSE' if hold=='paused' else
                   '~' if state=='charging' else '->' if state=='moving' else
                   '*' if state in ('working','unloading') else '')
            lbl.config(text='%s  %s' % (n, tag))
            pct_lbl.config(text='%.0f%%'%pct, fg=col)

        # mission info bar (top of main)
        k = (st or {}).get('kpi')
        lines = pl.performance_lines(k)
        self.mission_label.config(text='  |  '.join(lines[:3]))

        # Mission tab text
        self.perf_text.config(state='normal')
        self.perf_text.delete('1.0','end')
        self.perf_text.insert('end', '\n'.join(lines))
        self.perf_text.config(state='disabled')

        # Robots tab
        self.robots_tv.delete(*self.robots_tv.get_children())
        for row in pl.robot_rows(st):
            tags = []
            if 'PREM' in str(row[1]): tags.append('premium')
            if 'STOP' in str(row[6]) or 'estop' in str(row[6]): tags.append('hold')
            elif 'charg' in str(row[6]): tags.append('charging')
            self.robots_tv.insert('','end', values=row, tags=tags)

        # Tasks tab
        self.tasks_tv.delete(*self.tasks_tv.get_children())
        for row in pl.task_rows(st):
            tags = []
            if row[2] == 'premium': tags.append('premium')
            if row[4] == 'done': tags.append('done')
            self.tasks_tv.insert('','end', values=row, tags=tags)

        # run history
        if k and k.get('finished') and k.get('run_id') != self._saved_run:
            self._saved_run = k.get('run_id')
            e = pl.history_entry(k)
            self.history.append(e); pl.save_history(self.history)
            self.runs.insert('end', pl.history_text(e)); self.runs.see('end')

        # benchmark tab
        b = self.node.bench
        if b and b is not self._bench_seen:
            self._bench_seen = b
            self.bench_tv.delete(*self.bench_tv.get_children())
            for row in pl.benchmark_rows(b):
                tags = ['done'] if '*best' in row[0] else []
                self.bench_tv.insert('','end', values=row, tags=tags)
            self._msg('Benchmark: best score = %s' % b['best_score'])

        self.root.after(500, self.refresh)

    def run(self): self.root.mainloop()


def main():
    rclpy.init()
    node = PanelNode()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    try:
        App(node).run()
    finally:
        node.destroy_node(); rclpy.shutdown()


if __name__ == '__main__': main()
