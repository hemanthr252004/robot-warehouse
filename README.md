# Multi-Robot Warehouse Fleet Coordination (ROS 2 Humble)

A ROS 2 simulation that assigns warehouse pick-and-deliver tasks to a fleet of five robots, plans their routes, coordinates them on shared roads, and benchmarks four allocation strategies in a Gazebo warehouse (AWS small warehouse world).

> **Scope:** this repository is the simulation only. The hardware demo (a physical robot driven from the simulation) is not part of it.

## What it does

- **Task allocation** for 40 tasks across 5 robots with different payload limits (1 to 5 kg), speeds (0.5 to 0.9 m/s) and priorities. Premium tasks are restricted to two robots.
- **Our method, SVCA + WCPGA**, compared with three baselines on one scoring function: OPTICS + NSGA-II, GA + PSO, and a multi-agent RL baseline (MAPPO-style).
- **Road coordination:** a robot reserves every road segment on its full round trip before it leaves base, which avoids deadlock. Detours are found with A* around reserved roads.
- **Mission control:** a Tkinter control panel for START, PAUSE, RESUME and STOP per robot, algorithm and task selection, and live Mission, Robots, Tasks, History and Benchmark views.
- **KPIs:** makespan, total time, total distance, premium and normal finish times, area coverage, workload spread and battery use.

## Our method: SVCA + WCPGA

SVCA + WCPGA is the allocation method developed in this project.

1. **SVCA (Shapley-value clustering):** each robot and task gets a Shapley value from a cooperative game, estimated by sampling. Tasks are paired with robots, clusters are merged, and the clustering with the highest coalition value is kept.
2. **WCPGA:** a genetic algorithm that starts from the SVCA allocations. It evolves full assignments with workload-directed mutation and a local-search polish.

Against the baselines, SVCA + WCPGA is significantly better than OPTICS + NSGA-II and MAPPO, and tied with GA + PSO on solution quality (see the results below).

The control panel and benchmark table also include a variant, WCPGA + OPTICS. It is not part of the held-out study below.

## Results (held-out evaluation)

Tuned on 20 training instances, then evaluated on 60 held-out instances with an equal evaluation budget of 12,000 calls per run. Raw outputs are in `results/results_fair/`.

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

Summary: SVCA + WCPGA and GA + PSO are equal in solution quality. SVCA + WCPGA is significantly better than OPTICS + NSGA-II and MAPPO. GA + PSO is the fastest per run.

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

From the workspace folder (`~/warehouse_ws`):

```
colcon build --packages-select warehouse_fleet
source install/setup.bash
ros2 launch warehouse_fleet warehouse_fleet.launch.py
```

## Tests

From the package folder (`~/warehouse_ws/src/warehouse_fleet`):

```
python3 -m pytest test/ -q
```

All 7 tests pass on Ubuntu 22.04 with ROS 2 Humble.

## Requirements

- Ubuntu 22.04
- ROS 2 Humble
- Gazebo 11 with the AWS RoboMaker small warehouse world
- Python 3.10
- Packages listed in `requirements.txt`

## Possible next steps

- Add wheel encoders or odometry feedback to a physical robot, so the simulation can be checked against real motion.
- Test on larger warehouse layouts and with more robots.
- Add real-time re-planning when a robot fails mid-mission.

## Screenshots

**The warehouse in Gazebo (simulation, 5 robots):**

![Gazebo warehouse view](docs/screenshots/gazebo_warehouse_view.png)

**Control panel: a mission running (WCPGA + OPTICS, robots partly charging):**

![Mission running](docs/screenshots/mission_wcpga_optics_running.png)

**Control panel: finished missions, one per algorithm:**

| SVCA + WCPGA | OPTICS + NSGA-II | GA + PSO |
|---|---|---|
| ![SVCA + WCPGA](docs/screenshots/mission_svca_wcpga_finished.png) | ![OPTICS + NSGA-II](docs/screenshots/mission_optics_nsga2_finished.png) | ![GA + PSO](docs/screenshots/mission_ga_pso_finished.png) |

**Benchmark table (single run, all algorithms):**

![Benchmark table](docs/screenshots/benchmark_all_algorithms.png)

The benchmark table is a single run on one instance. The results table above (60 held-out instances) is the statistically reliable comparison.
