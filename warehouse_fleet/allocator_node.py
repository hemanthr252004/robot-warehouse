"""ROS 2 node: task allocator (NSGA-II / GA / SVCA / PSO / WCPGA / WCPGA+OPTICS hybrid).

Control-panel flow  : the panel publishes /fleet_command {"cmd":"start", ...} -> this node selects the
                      tasks (normal range + ticked premium tasks), runs the chosen algorithm and
                      publishes /task_allocation.  "add_premium" hands more premium tasks to a running mission.
Command-line flow   : ros2 service call /assign_all std_srvs/srv/Trigger {}
                      (assigns every waiting task with allocation.default_algorithm from fleet.yaml)
RViz "Publish Point" adds one extra task (snapped to the nearest road, 1 kg normal).

Publishes : /task_allocation (std_msgs/String JSON, transient-local), /benchmark_result (String JSON)
Subscribes: /task_status, /clicked_point, /fleet_command
Services  : /assign_all, /reallocate (std_srvs/Trigger)
"""
import json
import threading

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from warehouse_fleet.allocation import Allocator
from warehouse_fleet.config import load_config
from warehouse_fleet.roads import RoadNetwork


class AllocatorNode(Node):
    def __init__(self):
        super().__init__('task_allocator')
        self.declare_parameter('config_file', '')
        cfg = load_config(self.get_parameter('config_file').value or None)
        self.alloc = Allocator(cfg, RoadNetwork(cfg))
        self.status = {}
        self._lock = threading.Lock()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(String, '/task_allocation', latched)
        self.bench_pub = self.create_publisher(String, '/benchmark_result', latched)
        self.create_subscription(String, '/task_status', self._on_status, 10)
        self.create_subscription(PointStamped, '/clicked_point', self._on_click, 10)
        self.create_subscription(String, '/fleet_command', self._on_cmd, 10)
        self.create_service(Trigger, '/assign_all', self._on_srv)
        self.create_service(Trigger, '/reallocate', self._on_srv)
        self._auto = None
        if cfg.get('fleet_manager', {}).get('auto_assign_on_start', False):
            self._auto = self.create_timer(3.0, self._auto_assign)
        self.get_logger().info(
            'Allocator ready: %d robots, %d tasks available. Use the control panel '
            '(python3 -m warehouse_fleet.control_panel) or: '
            'ros2 service call /assign_all std_srvs/srv/Trigger {}'
            % (len(self.alloc.robots), len(self.alloc.tasks)))

    def _on_status(self, msg):
        self.status = json.loads(msg.data)

    def _auto_assign(self):
        self._auto.cancel()
        self.assign()

    # ---- command-line flow -----------------------------------------------------------------
    def assign(self):
        with self._lock:
            res = self.alloc.assign_all(self.status)
        if res is None:
            self.get_logger().info('Nothing to assign - no waiting tasks')
            return None
        self._publish(res)
        return res

    def _publish(self, res):
        self.pub.publish(String(data=json.dumps(res)))
        self.get_logger().info(
            '%s allocation #%d: %d tasks, est. makespan %.0f s, total %.0f s, premium mean finish %.0f s, '
            'computed in %.3f s' % (res['label'], res['seq'], res['n_pending'], res['makespan'],
                                    res['total'], res['premium_mean'], res['runtime_s']))
        for name, r in res['robots'].items():
            self.get_logger().info('  %s [%s, priority %s] -> tasks %s  (%d premium, est. %.0f s, %.1f kg)'
                                   % (name, r.get('role', '-').upper(), r.get('priority', '-'),
                                      r['queue'], r.get('premium', 0), r['cost'], r['kg']))
        if res.get('orphans'):
            self.get_logger().warn('no robot can carry tasks %s' % res['orphans'])

    # ---- control-panel flow ------------------------------------------------------------------
    def _on_cmd(self, msg):
        try:
            c = json.loads(msg.data)
        except ValueError:
            return
        if c.get('cmd') == 'start':
            if self.status.get('run_active') and not self.status.get('estop'):
                self.get_logger().warn('START ignored: a run is still in progress')
                return
            self._start(c)
        elif c.get('cmd') == 'add_premium':
            self._add_premium(c)
        elif c.get('cmd') == 'benchmark':
            threading.Thread(target=self._benchmark, args=(c,), daemon=True).start()

    def _ids(self, c):
        n = c.get('normal')
        lo, hi = (int(n['lo']), int(n['hi'])) if n else (1, 0)      # 0 = no normal tasks
        return self.alloc.select_tasks(lo, hi, [int(t) for t in c.get('premium', [])])

    def _add_premium(self, c):
        """Hand extra premium tasks to the running mission (premium robots pick them up next)."""
        if not self.status.get('run_active'):
            self.get_logger().warn('ADD PREMIUM ignored: no run in progress - use START')
            return
        cur = {int(k) for k in self.status.get('tasks', {})}
        ids = [int(t) for t in c.get('premium', []) if int(t) not in cur
               and self.alloc.meta.get(int(t), {}).get('premium')]
        if not ids:
            self.get_logger().info('ADD PREMIUM: those premium tasks are already in this run')
            return
        with self._lock:
            res = self.alloc.allocate(c.get('algorithm'), ids, None, reset=False)
        if res:
            self._publish(res)

    def _start(self, c):
        ids = self._ids(c)
        if not ids:
            self.get_logger().warn('START: no tasks in the selected range')
            return
        with self._lock:
            res = self.alloc.allocate(c.get('algorithm'), ids, None, reset=True)
        if res:
            self._publish(res)

    def _benchmark(self, c):
        ids = self._ids(c)
        if not ids:
            return
        self.get_logger().info('Benchmark: running every algorithm on %d tasks ...' % len(ids))
        with self._lock:
            res = self.alloc.benchmark(ids, repeats=7)
        self.bench_pub.publish(String(data=json.dumps(res)))
        for r in res['rows']:
            self.get_logger().info('  %-26s %8.1f ms  makespan %7.1f s  score %8.1f' % (
                r['label'], r['runtime_ms'], r['makespan'], r['score']))
        self.get_logger().info('Benchmark: best score = %s' % res['best_score'])

    def _on_click(self, msg):
        tid = self.alloc.add_task(msg.point.x, msg.point.y)
        if tid is None:
            self.get_logger().warn(
                'Clicked point (%.2f, %.2f) is not near a road (1.5 m) - ignored'
                % (msg.point.x, msg.point.y))
            return
        x, y = self.alloc.tasks[tid]
        self.get_logger().info(
            'Task %d added on road node %s at (%.2f, %.2f). Run /assign_all to give it to a robot.'
            % (tid, self.alloc.task_node[tid], x, y))

    def _on_srv(self, _req, resp):
        res = self.assign()
        resp.success = res is not None
        resp.message = ('allocation #%d' % res['seq']) if res else 'nothing to assign'
        return resp


def main():
    rclpy.init()
    node = AllocatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
