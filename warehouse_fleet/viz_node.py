"""ROS 2 node: RViz visualisation of the map, tasks, robots, GA routes and task status.

Publishes: /warehouse_map (nav_msgs/OccupancyGrid, latched), /fleet_markers (MarkerArray)
"""
import json

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from warehouse_fleet.config import load_config, make_grid

GREY, GREEN, RED, GOLD = (0.6, 0.6, 0.6), (0.15, 0.8, 0.25), (0.9, 0.1, 0.1), (1.0, 0.82, 0.1)


def col(rgb, a=1.0):
    return ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(a))


class VizNode(Node):
    def __init__(self):
        super().__init__('fleet_viz')
        self.declare_parameter('config_file', '')
        cfg = load_config(self.get_parameter('config_file').value or None)
        self.grid = make_grid(cfg)
        self.names = [r['name'] for r in cfg['robots']]
        self.colors = {r['name']: r['color'] for r in cfg['robots']}
        self.home = {r['name']: (r['x'], r['y']) for r in cfg['robots']}
        self.tasks = {t['id']: (t['x'], t['y']) for t in cfg['tasks']}
        self.meta = {t['id']: (float(t.get('weight_kg', 1)), t.get('priority', 'normal'))
                     for t in cfg['tasks']}
        self.info = {r['name']: (r.get('payload_kg', 0), r.get('speed', 0)) for r in cfg['robots']}
        self.odom, self.status, self.alloc = {}, {}, {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.map_pub = self.create_publisher(OccupancyGrid, '/warehouse_map', latched)
        self.mk_pub = self.create_publisher(MarkerArray, '/fleet_markers', 10)
        self.create_subscription(String, '/task_status',
                                 lambda m: setattr(self, 'status', json.loads(m.data)), 10)
        self.create_subscription(String, '/task_allocation', self._on_alloc, latched)
        for n in self.names:
            self.create_subscription(Odometry, '/%s/odom' % n,
                                     lambda m, n=n: self.odom.__setitem__(n, m.pose.pose), 10)
        self._publish_map()
        self.create_timer(0.2, self._publish_markers)

    def _on_alloc(self, msg):
        self.alloc = json.loads(msg.data)
        for k, p in self.alloc.get('tasks', {}).items():
            self.tasks[int(k)] = tuple(p)
        for k, m in self.alloc.get('meta', {}).items():
            self.meta[int(k)] = (float(m['weight']), 'premium' if m['premium'] else 'normal')

    def _publish_map(self):
        g = self.grid
        data = np.zeros(g.raw_blocked.shape, dtype=np.int8)
        data[g.raw_blocked] = 100
        data[g.raw_unknown] = -1
        m = OccupancyGrid()
        m.header.frame_id = 'map'
        m.info.resolution = g.res
        m.info.height, m.info.width = data.shape
        m.info.origin.position.x, m.info.origin.position.y = g.ox, g.oy
        m.info.origin.orientation.w = 1.0
        m.data = data.ravel().tolist()
        self.map_pub.publish(m)

    def _mk(self, ns, i, typ, x=0.0, y=0.0, z=0.0):
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, i, typ, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
        m.pose.orientation.w = 1.0
        return m

    def _publish_markers(self):
        out = MarkerArray()
        st_tasks = self.status.get('tasks', {})
        st_rob = self.status.get('robots', {})
        order = {}
        for rn, rs in st_rob.items():
            seq = ([rs['active']] if rs.get('active') is not None else []) + rs.get('queue', [])
            for k, t in enumerate(seq):
                order[t] = (rn, k + 1)
        for tid, (x, y) in self.tasks.items():
            ts = st_tasks.get(str(tid))
            wkg, prio = self.meta.get(tid, (1.0, 'normal'))
            if ts is not None:
                wkg, prio = ts.get('weight', wkg), ts.get('priority', prio)
            sel = ts is not None or not st_tasks          # before the first run every task shows
            ts = ts or {}
            state, rn = ts.get('state', 'pending'), ts.get('robot')
            rgb = self.colors.get(rn, GREY)
            if not sel:
                c, size, a = GREY, 0.3, 0.25
            elif state == 'done':
                c, size, a = GREEN, 0.38, 0.9
            elif state == 'active':
                c, size, a = rgb, 0.65, 1.0
            elif state == 'assigned':
                c, size, a = rgb, 0.5, 0.6
            elif state in ('failed', 'cancelled'):
                c, size, a = RED, 0.5, 0.9
            else:
                c, size, a = GREY, 0.5, 0.8
            d = self._mk('task', tid, Marker.CYLINDER, x, y, 0.05)
            d.scale.x = d.scale.y = size
            d.scale.z = 0.1
            d.color = col(c, a)
            out.markers.append(d)
            if prio == 'premium' and sel:                  # gold ring marks premium tasks
                ring = self._mk('task_premium', tid, Marker.CYLINDER, x, y, 0.02)
                ring.scale.x = ring.scale.y = size + 0.22
                ring.scale.z = 0.04
                ring.color = col(GOLD, 0.95)
                out.markers.append(ring)
            t = self._mk('task_label', tid, Marker.TEXT_VIEW_FACING, x, y, 0.55)
            t.scale.z = 0.34 if sel else 0.26
            t.color = col((1, 1, 1), 1.0 if sel else 0.35)
            tag = '%s %.0fkg' % ('P' if prio == 'premium' else 'N', wkg)
            if state == 'done':
                t.text = 'T%d done' % tid
            elif tid in order:
                t.text = 'T%d %s > R%s #%d' % (tid, tag, order[tid][0][-1], order[tid][1])
            else:
                t.text = 'T%d %s' % (tid, tag)
            out.markers.append(t)
        for i, n in enumerate(self.names):
            rs = st_rob.get(n, {})
            pose = self.odom.get(n)
            if pose is not None:
                b = self._mk('robot', i, Marker.CUBE, pose.position.x, pose.position.y, 0.1)
                b.pose.orientation = pose.orientation
                b.scale.x, b.scale.y, b.scale.z = 0.45, 0.32, 0.2
                b.color = col(self.colors[n])
                out.markers.append(b)
                lab = self._mk('robot_label', i, Marker.TEXT_VIEW_FACING,
                               pose.position.x, pose.position.y, 0.8)
                lab.scale.z = 0.4
                lab.color = col(self.colors[n])
                pk, sp = self.info.get(n, (0, 0))
                flag = (' STOP' if rs.get('hold') == 'estop' else ' HOLD') if rs.get('hold') else ''
                lab.text = 'R%s %s %.0fkg %.1fm/s %.0f%% %s%s %s/%s' % (
                    n[-1], 'PREM' if rs.get('role') == 'premium' else '', pk, sp,
                    rs.get('battery', 100.0), rs.get('state', ''), flag,
                    rs.get('done', 0), rs.get('total', 0))
                out.markers.append(lab)
            line = self._mk('route', i, Marker.LINE_STRIP)
            route = rs.get('route', [])
            if len(route) >= 2:
                line.scale.x = 0.07
                line.color = col(self.colors[n], 0.85)
                line.points = [Point(x=float(p[0]), y=float(p[1]), z=0.06) for p in route]
            else:
                line.action = Marker.DELETE
            out.markers.append(line)
        g = self.status.get('alloc') or {}
        k = self.status.get('kpi') or {}
        title = self._mk('title', 0, Marker.TEXT_VIEW_FACING, 0.0, 11.8, 1.0)
        title.scale.z = 0.7
        title.color = col((1, 1, 0.3))
        flag = ' | ESTOP' if self.status.get('estop') else (' | PAUSED' if self.status.get('paused') else '')
        title.text = '%s | est. makespan %s s | done %s/%s | coverage %.1f%%%s' % (
            g.get('label') or 'no allocation yet', g.get('makespan', '-'),
            self.status.get('n_done', 0), self.status.get('n_tasks', len(self.tasks)),
            k.get('coverage_pct', 0.0), flag)
        out.markers.append(title)
        self.mk_pub.publish(out)


def main():
    rclpy.init()
    node = VizNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
