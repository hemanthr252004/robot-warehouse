"""ROS 2 node: drives the robots along the roads and runs the task cycle.

Subscribes: /task_allocation, /fleet_command (pause|resume|estop|abort, optional "robots": [...]),
            /<robot>/odom
Publishes : /<robot>/cmd_vel, /task_status (std_msgs/String JSON, 2 Hz),
            /road_markers (visualization_msgs/MarkerArray) - the road network, for RViz
When a run is complete the full KPI report (times, distance, utilisation, area coverage %)
is printed to this terminal.
"""
import json
import math
from datetime import datetime

import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from warehouse_fleet.config import load_config, make_grid
from warehouse_fleet.coverage import Coverage
from warehouse_fleet.fleet_core import FleetCore
from warehouse_fleet.kpi import battery_line, format_report
from warehouse_fleet.roads import RoadNetwork


class TaskManager(Node):
    def __init__(self):
        super().__init__('task_manager')
        self.declare_parameter('config_file', '')
        cfg = load_config(self.get_parameter('config_file').value or None)
        self.roads = RoadNetwork(cfg)
        cov = None
        try:                                   # area coverage needs the occupancy map
            cov = Coverage(make_grid(cfg), cfg.get('coverage', {}).get('radius', 1.0),
                           [r['name'] for r in cfg['robots']])
        except Exception as e:                 # noqa: BLE001 - keep running without coverage
            self.get_logger().warn('area coverage disabled (map not loaded): %s' % e)
        self.core = FleetCore(cfg, self.roads, cov)
        self.wait_at_base = cfg['control'].get('wait_at_base', 3.0)
        self.poses = {}
        self.cmd_pub = {}
        for name in self.core.robots:
            self.cmd_pub[name] = self.create_publisher(Twist, '/%s/cmd_vel' % name, 10)
            self.create_subscription(Odometry, '/%s/odom' % name,
                                     lambda m, n=name: self._on_odom(n, m), 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, '/task_allocation', self._on_alloc, latched)
        self.create_subscription(String, '/fleet_command', self._on_cmd, 10)
        self.status_pub = self.create_publisher(String, '/task_status', 10)
        self.road_pub = self.create_publisher(MarkerArray, '/road_markers', latched)
        self.create_timer(0.05, self._tick)
        self.create_timer(0.5, self._publish_status)
        self.create_timer(2.0, self._publish_roads)
        self.create_timer(float((cfg.get('battery') or {}).get('log_every_s', 15)), self._log_battery)
        self._prev = dict(self.core.task_state)
        self._rprev = {n: r.state for n, r in self.core.robots.items()}
        self._finished = False
        self._acc_wall = {}
        self._last_seq = 0

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, name, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.poses[name] = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def _on_alloc(self, msg):
        alloc = json.loads(msg.data)
        if alloc.get('seq', 0) <= self._last_seq and not alloc.get('reset'):
            return
        self._last_seq = alloc.get('seq', 0)
        if not self.core.apply_allocation(alloc):
            self._flush_events()
            return
        self.get_logger().info(
            'Applied %s allocation #%s (run %s): %d tasks | est. makespan %.0f s | allocation took %.3f s'
            % (alloc.get('label', 'GA'), alloc.get('seq'), alloc.get('run_id', '-'),
               alloc.get('n_pending', 0), alloc.get('makespan', 0.0), alloc.get('runtime_s', 0.0)))
        for name, info in alloc['robots'].items():
            r = self.core.robots[name]
            self.get_logger().info('  %s [%s, priority %d, workload %.0f kg, %.2f m/s, battery %.0f%%] queue: %s'
                                   '  assigned %.1f kg (%d premium)' % (
                                       name, r.role.upper(), r.priority, r.payload, r.speed, r.battery,
                                       info['queue'], info.get('kg', 0.0), info.get('premium', 0)))
        self._prev = dict(self.core.task_state)
        self._finished = False
        self._flush_events()

    def _on_cmd(self, msg):
        try:
            c = json.loads(msg.data)
        except ValueError:
            return
        cmd = c.get('cmd')
        if cmd in ('pause', 'resume', 'estop', 'abort'):
            self.core.command(cmd, c.get('robots') or None)       # None / [] = every robot
            self._flush_events()

    def _flush_events(self):
        for line in self.core.events:
            self.get_logger().info(line)
        self.core.events.clear()

    def _tick(self):
        cmds = self.core.tick(self._now(), self.poses)
        for name, (v, w) in cmds.items():
            t = Twist()
            t.linear.x, t.angular.z = float(v), float(w)
            self.cmd_pub[name].publish(t)
        self._flush_events()
        for tid, st in self.core.task_state.items():
            if self._prev.get(tid) != st:
                if st in ('active', 'done', 'failed'):
                    m = self.core.meta.get(tid, {})
                    msg = 'task %d [%s, %.0f kg] -> %s (%s)' % (
                        tid, 'premium' if m.get('premium') else 'normal', m.get('weight', 0),
                        st, self.core.task_robot.get(tid))
                    rb = self.core.robots.get(self.core.task_robot.get(tid))
                    msg += ' | battery %.0f%%' % rb.battery if rb else ''
                    if st == 'active':
                        self._acc_wall[tid] = datetime.now()
                        msg += ' | accepted at %s' % self._acc_wall[tid].strftime('%I:%M:%S %p')
                    elif st == 'done' and tid in self.core.task_kpi:
                        _, took = self.core.task_kpi[tid]
                        acc = self._acc_wall.get(tid)
                        msg += ' | accepted at %s | finished at %s | task time %.1f s' % (
                            acc.strftime('%I:%M:%S %p') if acc else '--:--:--',
                            datetime.now().strftime('%I:%M:%S %p'), took)
                    self.get_logger().info(msg)
                self._prev[tid] = st
        for name, r in self.core.robots.items():
            if r.state != self._rprev[name]:
                if self._rprev[name] == 'returning' and r.state == 'idle':
                    tid = r.last_tid
                    if tid in self.core.return_kpi and tid in self.core.task_kpi:
                        total = self.core.return_kpi[tid][1]
                        took = self.core.task_kpi[tid][1]
                        self.get_logger().info(
                            'task %d -> back at base (%s) | returned at %s | '
                            'return leg %.1f s | total round trip %.1f s' % (
                                tid, name, datetime.now().strftime('%I:%M:%S %p'),
                                total - took, total))
                    if r.queue:
                        self.get_logger().info(
                            '%s back at base - next task %s in %.0f s' % (
                                name, r.queue[0], self.wait_at_base))
                    else:
                        self.get_logger().info('%s back at base - all its tasks done' % name)
                self._rprev[name] = r.state
        if self.core.run_closed and not self._finished:
            self._finished = True
            self.get_logger().info('RUN COMPLETE - all robots are back at base\n'
                                   + format_report(self.core.summary(), self.core.task_rows()))

    def _log_battery(self):
        if not self.core.started:
            return
        rob = {n: {'state': r.state, 'battery': r.battery, 'hold': r.hold, 'off_duty': r.off_duty}
               for n, r in self.core.robots.items()}
        self.get_logger().info(battery_line(rob))

    def _publish_status(self):
        self.status_pub.publish(String(data=json.dumps(self.core.status(self._now()))))

    def _publish_roads(self):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns, m.id = 'roads', 0
        m.type, m.action = Marker.LINE_LIST, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = 0.07
        m.color.r, m.color.g, m.color.b, m.color.a = 0.95, 0.85, 0.10, 0.9
        for a, b in self.roads.links:
            for n in (a, b):
                x, y = self.roads.pos[n]
                m.points.append(Point(x=float(x), y=float(y), z=0.05))
        self.road_pub.publish(MarkerArray(markers=[m]))


def main():
    rclpy.init()
    node = TaskManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
