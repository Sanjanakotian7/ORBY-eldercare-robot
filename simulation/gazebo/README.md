# ORBY — Gazebo simulation world

A furnished room (sofa, bed, table, cabinet, chair, walls and a door) with a model of ORBY at its real size, plus a simple person model.

The ORBY model has:
- differential drive
- a Pi camera with a 62° view
- a VL53L0X-style distance sensor

| File | Purpose |
|---|---|
| `layout.py` | Room, furniture and start positions (edit to change the room) |
| `gen_world.py` | Writes `worlds/orby_home.sdf` from `layout.py` |
| `worlds/orby_home.sdf` | The ready-to-run world |

## Run (Gazebo Harmonic, `gz sim`)

```bash
cd simulation/gazebo
gz sim worlds/orby_home.sdf
```

Drive the robot from a second terminal:

```bash
gz topic -t /model/orby/cmd_vel -m gz.msgs.Twist -p "linear: {x: 0.2}, angular: {z: 0.0}"
gz topic -t /model/orby/cmd_vel -m gz.msgs.Twist -p "linear: {x: 0.0}, angular: {z: 0.8}"
gz topic -t /model/orby/cmd_vel -m gz.msgs.Twist -p "linear: {x: 0.0}, angular: {z: 0.0}"
```

Sensor topics:
- `/orby/camera`: open it in the GUI's Image Display
- `/orby/tof`: laser distance
- `/model/orby/odometry`

**Gazebo Fortress** (`ign gazebo`) needs two replacements in the SDF:
- `gz-sim-` → `ignition-gazebo-`
- `gz::sim::systems::` → `ignition::gazebo::systems::`

> Status: the world and robot model are complete. An autonomous controller for the simulation (the same patrol / follow / fall logic as `orby_app.py`) is planned.
