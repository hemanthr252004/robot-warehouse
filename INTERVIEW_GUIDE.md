# Interview guide: what to show and what to say

## Show in this order (about 10 minutes)

1. **Launch and run (2 min).** One command starts Gazebo, five robots, the allocator, the task manager and RViz. Press START in the control panel.
2. **Control panel (2 min).** Show the algorithm choice, per-robot STOP and PAUSE, and the Mission tab summary.
3. **Architecture (2 min).** Open `launch/warehouse_fleet.launch.py` and `task_manager_node.py`. Explain how the allocator, task manager and visualisation nodes talk over ROS topics.
4. **Road coordination (2 min).** Open `fleet_core.py` at `_reserve_route` and `_step`. Explain that a robot reserves its whole round trip before leaving base, which prevents deadlock.
5. **Algorithms and evaluation (2 min).** Open `results/results_fair/summary.json` and `test/test_algorithms.py`. Explain the held-out method.

## Talking points

- **Industrial relevance:** fleet task allocation, route planning and battery-aware scheduling are standard problems in warehouse automation.
- **Engineering discipline:** the benchmark tunes on training instances and reports on held-out instances with equal budgets and paired significance tests. This avoids the common error of cherry-picking a winner from one run.
- **Modular design:** the allocation algorithms, the state machine, the routing and the UI are separate modules, so each can be tested alone.
- **Testing:** unit tests check that every task is assigned exactly once, that every algorithm is feasible, and that the trip cycle completes.

## Questions you may be asked, with answers

**What does makespan mean?** The time from start until the last robot finishes its last task. Lower is better.

**Which algorithm is best?** SVCA + WCPGA and GA + PSO are statistically tied on 60 held-out instances. SVCA + WCPGA is significantly better than OPTICS + NSGA-II and MAPPO. Do not claim a single winner from one run.

**Why was the single-run table in the screenshot different from the held-out numbers?** One run is one random instance and one seed. The held-out table averages over 60 instances, so it is the more reliable comparison.

**What is the difference between total time and makespan?** Total time adds up all robots' working time. Makespan is the finish time of the whole job.

**How do robots avoid conflicts?** Each robot reserves its full round trip before leaving base. If a road is taken, it takes a detour or waits. Priority rules decide who yields on a shared road.

**How is the scoring function defined?** It combines makespan, total time, premium finish time and workload spread, with a penalty for infeasible assignments. Lower is better.

**Why are there premium tasks?** They model priority orders. Only two robots are allowed to take them, and they are dispatched first.

**What would you improve?** Add real-time re-planning when a robot fails, use learned models for the allocation step, and run the benchmark on larger warehouses.

**What was the hardest part?** Making the traffic reservation deadlock-free without making robots wait too long at base.

## Be honest about limits

- The simulation is a small warehouse with five robots and 40 tasks.
- The coordination logic handles a single shared floor. It does not model real sensor noise.
- Benchmark results depend on the instance generator and the scoring weights.
