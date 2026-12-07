# Multi-Robot Warehouse Fleet Coordination (ROS 2 Humble)

A ROS 2 system that assigns warehouse pick-and-deliver tasks to a fleet of five robots, plans their routes, coordinates them on shared roads, and benchmarks four allocation strategies on a simulated warehouse (Gazebo, AWS small warehouse world).

## What it does

- **Task allocation** for 40 tasks across 5 robots with different payload limits (1 to 5 kg), speeds (0.5 to 0.9 m/s) and priorities. Premium tasks are restricted to two robots.
- **Four allocation strategies** compared on one scoring function: a clustering-based hybrid (SVCA + WCPGA), a clustering plus multi-objective GA (OPTICS + NSGA-II), a swarm-seeded GA (PSO + WCPGA), and a multi-agent RL baseline (MAPPO-style).
- **Road coordination:** a robot reserves every road segment on its full round trip before it leaves base, which avoids deadlock. Detours are found with A* around reserved roads.
- **Mission control:** a Tkinter control panel for START, PAUSE, RESUME, STOP per robot, algorithm and task selection, live Mission, Robots, Tasks, History and Benchmark views.
- **KPIs:** makespan, total time, total distance, premium and normal finish times, area coverage, workload spread and battery use.

## Results (held-out evaluation)

Tuned on 20 training instances, then evaluated on 60 held-out instances with an equal evaluation budget of 12,000 calls per run (`results/results_fair/`).

| Algorithm | Mean score (lower is better) | Mean makespan (s) | Mean time per run (s) |
|---|---|---|---|
| SVCA + WCPGA | 761.3 | 536.7 | 0.37 |
| GA + PSO | 761.6 | 537.0 | 0.28 |
| OPTICS + NSGA-II | 767.3 | 542.4 | 2.87 |
| MAPPO | 763.2 | 539.0 | 0.60 |

Paired comparison of SVCA + WCPGA against the others (Holm-corrected):
- vs GA + PSO: difference -0.23, p = 0.44 (not significant, the two are tied)
- vs MAPPO: difference -1.87, p = 0.035
- vs OPTICS + NSGA-II: difference -5.97, p < 0.001

The honest summary: SVCA + WCPGA and GA + PSO are equal in quality, SVCA + WCPGA is significantly better than OPTICS + NSGA-II and MAPPO, and GA + PSO is fastest in evaluation count.

## Repository layout

```
launch/warehouse_fleet.launch.py   one launch file: Gazebo, 5 robots, allocator, task manager, RViz
config/fleet.yaml                  robots, tasks, road-network and battery settings
config/fleet_base.yaml             base layout and defaults
maps/warehouse_map.pgm             occupancy map (286 x 423 px at 0.05 m, about 14.3 m x 21.2 m)
models/robot.sdf.template          robot model
warehouse_fleet/
  algorithms.py                    the four allocation strategies
  ga.py, batch_ga.py               genetic-algorithm core and batched evaluation
  allocation.py, allocator_node.py allocation service and ROS node
  fleet_core.py                    task state machine, battery model, road reservation
  task_manager_node.py             ROS node: publishes velocity commands and handles mission signals
  roads.py, grid.py                road network, A* routing, occupancy grid
  coverage.py, kpi.py              coverage and performance metrics
  layout_builder.py                builds the road network from the map
  validate_config.py, validate_roads.py  configuration checks
  control_panel.py, panel_logic.py Tkinter control panel
  viz_node.py                      visualisation topics for RViz
  experiments.py, fair_experiments.py, bench_allocators.py  benchmark scripts
  headless_sim.py                  mission logic without Gazebo (library module)
test/                              unit and integration tests
results/results_fair/              held-out benchmark outputs
```

## Running

```
colcon build --packages-select warehouse_fleet
source install/setup.bash
ros2 launch warehouse_fleet warehouse_fleet.launch.py
```

Tests:

```
python3 -m pytest test/   (needs the package installed or on PYTHONPATH)
```

## Requirements

ROS 2 Humble, Gazebo 11 with the AWS RoboMaker small warehouse world, Python 3.10, and the packages in `requirements.txt`.
