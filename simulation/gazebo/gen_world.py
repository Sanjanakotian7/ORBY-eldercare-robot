"""Writes worlds/orby_home.sdf from layout.py (run once; the .sdf is already included)."""
import math
import os
from layout import (FURNITURE, WALL_H, ROBOT_START, PERSON_START, walls)

HERE = os.path.dirname(os.path.abspath(__file__))


def box_model(name, cx, cy, sx, sy, h, rgb):
    r, g, b = rgb
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx} {cy} {h / 2} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{sx} {sy} {h}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{sx} {sy} {h}</size></box></geometry>
          <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material></visual>
      </link>
    </model>"""


def wheel(name, y):
    return f"""
      <link name="{name}">
        <pose>0 {y} 0.0215 -1.5708 0 0</pose>
        <inertial><mass>0.05</mass><inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>0.0215</radius><length>0.015</length></cylinder></geometry>
          <surface><friction><ode><mu>1.2</mu><mu2>1.2</mu2></ode></friction></surface></collision>
        <visual name="v"><geometry><cylinder><radius>0.0215</radius><length>0.015</length></cylinder></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material></visual>
      </link>
      <joint name="{name}_joint" type="revolute">
        <parent>chassis</parent><child>{name}</child>
        <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis>
      </joint>"""


def robot():
    x, y, yaw = ROBOT_START
    return f"""
    <model name="orby">
      <pose>{x} {y} 0.005 0 0 {yaw}</pose>
      <link name="chassis">
        <pose>0 0 0 0 0 0</pose>
        <inertial><pose>0 0 0.05 0 0 0</pose><mass>0.8</mass>
          <inertia><ixx>0.002</ixx><iyy>0.002</iyy><izz>0.002</izz></inertia></inertial>
        <collision name="base"><pose>0 0 0.055 0 0 0</pose>
          <geometry><cylinder><radius>0.075</radius><length>0.07</length></cylinder></geometry></collision>
        <visual name="base"><pose>0 0 0.055 0 0 0</pose>
          <geometry><cylinder><radius>0.075</radius><length>0.07</length></cylinder></geometry>
          <material><ambient>0.92 0.92 0.95 1</ambient><diffuse>0.92 0.92 0.95 1</diffuse></material></visual>
        <visual name="dome"><pose>0 0 0.09 0 0 0</pose>
          <geometry><sphere><radius>0.07</radius></sphere></geometry>
          <material><ambient>0.85 0.9 1 0.6</ambient><diffuse>0.85 0.9 1 0.6</diffuse></material></visual>
        <visual name="status_light"><pose>0 0 0.045 0 0 0</pose>
          <geometry><cylinder><radius>0.077</radius><length>0.01</length></cylinder></geometry>
          <material><ambient>0.1 0.6 0.8 1</ambient><diffuse>0.1 0.6 0.8 1</diffuse>
            <emissive>0.1 0.6 0.8 1</emissive></material></visual>
        <visual name="camera"><pose>0.05 0 0.15 0 0 0</pose>
          <geometry><box><size>0.02 0.03 0.02</size></box></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material></visual>
        <collision name="caster_f"><pose>0.055 0 0.01 0 0 0</pose>
          <geometry><sphere><radius>0.01</radius></sphere></geometry>
          <surface><friction><ode><mu>0</mu><mu2>0</mu2></ode></friction></surface></collision>
        <collision name="caster_b"><pose>-0.055 0 0.01 0 0 0</pose>
          <geometry><sphere><radius>0.01</radius></sphere></geometry>
          <surface><friction><ode><mu>0</mu><mu2>0</mu2></ode></friction></surface></collision>
        <!-- Pi Camera V2: 62.2 deg wide, tilted 10 deg up like the real robot -->
        <sensor name="pi_camera" type="camera">
          <pose>0.06 0 0.15 0 -0.17 0</pose>
          <camera><horizontal_fov>1.0856</horizontal_fov>
            <image><width>640</width><height>480</height></image>
            <clip><near>0.05</near><far>20</far></clip></camera>
          <always_on>1</always_on><update_rate>10</update_rate><visualize>true</visualize>
          <topic>/orby/camera</topic>
        </sensor>
        <!-- VL53L0X-style laser distance sensor: 25 deg cone, 2 m -->
        <sensor name="tof" type="gpu_lidar">
          <pose>0.075 0 0.05 0 0 0</pose>
          <lidar><scan><horizontal><samples>5</samples><resolution>1</resolution>
            <min_angle>-0.218</min_angle><max_angle>0.218</max_angle></horizontal></scan>
            <range><min>0.03</min><max>2.0</max><resolution>0.001</resolution></range></lidar>
          <always_on>1</always_on><update_rate>10</update_rate><visualize>true</visualize>
          <topic>/orby/tof</topic>
        </sensor>
      </link>
{wheel("left_wheel", 0.075)}
{wheel("right_wheel", -0.075)}
      <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
        <left_joint>left_wheel_joint</left_joint>
        <right_joint>right_wheel_joint</right_joint>
        <wheel_separation>0.15</wheel_separation>
        <wheel_radius>0.0215</wheel_radius>
        <max_linear_velocity>0.65</max_linear_velocity>
        <topic>/model/orby/cmd_vel</topic>
        <odom_topic>/model/orby/odometry</odom_topic>
        <odom_publish_frequency>20</odom_publish_frequency>
      </plugin>
    </model>"""


def person():
    x, y = PERSON_START
    skin, shirt, trousers = "0.85 0.65 0.5", "0.2 0.45 0.75", "0.2 0.2 0.25"
    parts = [("legs", "box", "0.30 0.18 0.85", "0 0 0.425", trousers),
             ("torso", "box", "0.38 0.22 0.60", "0 0 1.15", shirt),
             ("arm_l", "box", "0.08 0.08 0.60", "0 0.23 1.15", shirt),
             ("arm_r", "box", "0.08 0.08 0.60", "0 -0.23 1.15", shirt),
             ("head", "sphere", "0.11", "0 0 1.58", skin)]
    vis = ""
    for n, g, size, pose, col in parts:
        geom = f"<box><size>{size}</size></box>" if g == "box" else f"<sphere><radius>{size}</radius></sphere>"
        vis += f"""
        <visual name="{n}"><pose>{pose} 0 0 0</pose><geometry>{geom}</geometry>
          <material><ambient>{col} 1</ambient><diffuse>{col} 1</diffuse></material></visual>"""
    return f"""
    <model name="person">
      <static>true</static>
      <pose>{x} {y} 0 0 0 0</pose>
      <link name="body">{vis}
        <collision name="c"><pose>0 0 0.85 0 0 0</pose><geometry><box><size>0.4 0.3 1.7</size></box></geometry></collision>
      </link>
    </model>"""


def world():
    models = "".join(box_model(n, *v) for n, v in FURNITURE.items())
    for i, (cx, cy, sx, sy) in enumerate(walls()):
        models += box_model(f"wall_{i}", cx, cy, sx, sy, WALL_H, (0.92, 0.9, 0.85))
    return f"""<?xml version="1.0" ?>
<!-- ORBY eldercare robot - home simulation (generated by gen_world.py) -->
<sdf version="1.9">
  <world name="orby_home">
    <physics name="1ms" type="ignored"><max_step_size>0.002</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <gui fullscreen="0">
      <camera name="user_camera"><pose>-4.5 -5.5 5.5 0 0.75 0.85</pose></camera>
    </gui>
    <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.75 0.85 0.95 1</background><shadows>true</shadows></scene>
    <light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse><specular>0.2 0.2 0.2 1</specular><direction>-0.4 0.3 -0.9</direction></light>
    <light type="point" name="room_light"><pose>0 0 2.6 0 0 0</pose><diffuse>0.5 0.5 0.5 1</diffuse>
      <attenuation><range>12</range><constant>0.6</constant><linear>0.05</linear><quadratic>0.01</quadratic></attenuation></light>
    <model name="floor">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>30 30</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>30 30</size></plane></geometry>
          <material><ambient>0.78 0.72 0.62 1</ambient><diffuse>0.78 0.72 0.62 1</diffuse></material></visual>
      </link>
    </model>{models}{robot()}{person()}
  </world>
</sdf>
"""


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "worlds"), exist_ok=True)
    p = os.path.join(HERE, "worlds", "orby_home.sdf")
    with open(p, "w") as f:
        f.write(world())
    print("wrote", p)
