"""Config / path helpers shared by all nodes (no ROS imports)."""
import os

import yaml

from warehouse_fleet.grid import GridMap

try:
    from ament_index_python.packages import get_package_share_directory
except ImportError:                      # running tests outside a ROS install
    get_package_share_directory = None


def pkg_dir():
    env = os.environ.get('WAREHOUSE_FLEET_PKG')
    if env:
        return env
    if get_package_share_directory is not None:
        try:
            return get_package_share_directory('warehouse_fleet')
        except Exception:
            pass
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.path.join(pkg_dir(), 'config', 'fleet.yaml')
    with open(path) as f:
        return yaml.safe_load(f)


def make_grid(cfg):
    p = cfg['planning']
    return GridMap(
        os.path.join(pkg_dir(), 'maps', cfg['map']['pgm']),
        cfg['map']['resolution'], cfg['map']['origin'],
        plan_res=p['resolution'],
        inflate=p['robot_radius'] + p['safety_margin'],
        extra_rects=p.get('extra_obstacles', []))
