# Cartesian Control and Inverse Kinematics for Robotic Arms

`cartesian_control` turns a desired tool pose and joint feedback into joint velocities or an inverse kinematics solution. Select the base and tip of a serial chain in an expanded URDF.

- **Cartesian control** computes damped joint rates with an optional first-joint posture objective.
- **Inverse kinematics** solves from measured positions and checks both translation and rotation error.
- **Integration** uses standard stamped poses and named joint states.

The package does not check collisions, generate trajectories or drive hardware.

For use without a ROS 2 install prefix, see [Standalone Usage](docs/standalone/standalone_usage.md).

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Algorithm, assumptions and failure behavior |
| [ROS 2 Usage](docs/ros2-usage.md) | Topics, parameters, remapping and migration |
| [ROS 2 Testing](docs/testing.md) | Package tests, launch checks and coverage |
| [Standalone Usage](docs/standalone/standalone_usage.md) | Python installation and example |
| [Standalone Testing](docs/standalone/standalone_testing.md) | Numerical tests and coverage |


---



## Table of Contents

- [Original ROS 2 Demonstrations](#original-ros-2-demonstrations)
- [Installation & Setup](#installation--setup)
  - [Dependencies](#dependencies)
  - [Building the Package](#building-the-package)
- [Usage](#usage)
  - [Launch](#launch)
- [Important Notes](#important-notes)


---



## Original ROS 2 Demonstrations

| UR5 Robot | Franka Robot |
|---|---|
| [![YouTube Video 1](https://img.youtube.com/vi/pFHAs-Gojnc/0.jpg)](https://www.youtube.com/watch?v=pFHAs-Gojnc) | [![YouTube Video 2](https://img.youtube.com/vi/uELyix2vK3o/0.jpg)](https://www.youtube.com/watch?v=uELyix2vK3o) |

These videos show the [original implementation](https://github.com/dimitris-anastasiou/cartesian-control-IK/tree/9fb423f) in an external simulation environment. The simulator is outside this package.


---



## Installation & Setup


### Dependencies

Use Ubuntu 24.04 with ROS 2 Jazzy, Git, `colcon` and `rosdep`. In Bash outside any virtual environment, create a workspace and clone the default branch.

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/cartesian_control_ws/src
cd ~/cartesian_control_ws
git clone https://github.com/dimitris-anastasiou/cartesian-control-IK.git src/cartesian-control-IK
# To review an open dev branch, uncomment the next line before building.
# git -C src/cartesian-control-IK switch --track origin/dev
```

From the workspace root, run `sudo rosdep init` once if needed. Install package dependencies.

```bash
rosdep update &&
rosdep install --from-paths src --ignore-src -r -y
```


### Building the Package

From the same workspace root, build and source the overlay.

```bash
colcon build --packages-up-to cartesian_control &&
source install/setup.bash
```


---



## Usage


### Launch

From the sourced workspace root, prepare a robot-specific configuration.

```bash
cp src/cartesian-control-IK/cartesian_control/config/cartesian_control.yaml arm.yaml
# Set rd_file to an absolute expanded URDF path and select base_link and tip_link.
```

After editing `arm.yaml`, launch from the same directory.

```bash
ros2 launch cartesian_control cartesian_control.launch.py params_file:="$PWD/arm.yaml"
```

The node waits for joint feedback and a target. See [ROS 2 Usage](docs/ros2-usage.md), [Standalone Usage](docs/standalone/standalone_usage.md) and [Architecture](docs/architecture.md). [MIT license](LICENSE).


---



> ## IMPORTANT NOTES
>
> Outputs are one-shot references. A downstream controller must enforce command expiry, joint limits and collision constraints.
