# ROS 2 Usage

Connect the installed node to an existing stack. See [Architecture](architecture.md), [Standalone Usage](standalone/standalone_usage.md) and [ROS 2 Testing](testing.md).


---



## Table of Contents

- [Bringup](#bringup)
- [Interfaces](#interfaces)
- [Parameters](#parameters)
- [Migration](#migration)
- [Important Notes](#important-notes)


---



## Bringup

After [building](../README.md#building-the-package) and [configuring arm.yaml](../README.md#launch), run from the workspace root in Bash.

```bash
cd ~/cartesian_control_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch cartesian_control cartesian_control.launch.py namespace:=robot_1 \
    params_file:="$PWD/arm.yaml" joint_states:=feedback
```

From a second shell, inspect resolved names.

```bash
cd ~/cartesian_control_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 node info /robot_1/cartesian_control
```

Expect `/robot_1/feedback` and namespaced interfaces. This verifies graph registration only. Each topic or service below is a launch argument. Remap shared services to their actual names. Namespaces do not rewrite frame IDs.


---



## Interfaces

| Relative name | Direction and type | Contract |
|---|---|---|
| `joint_states` | Input `sensor_msgs/msg/JointState` | Complete named positions with unique names, using sensor data QoS |
| `cartesian_command` | Input `geometry_msgs/msg/PoseStamped` | Compute one velocity reference |
| `ik_command` | Input `geometry_msgs/msg/PoseStamped` | Solve for joint positions |
| `joint_velocities` | Output `sensor_msgs/msg/JointState` | Named velocity array |
| `joint_command` | Output `sensor_msgs/msg/JointState` | Named position array |

Publish targets repeatedly for feedback control. Each command uses the latest complete joint snapshot. The node processes one callback at a time. Long IK searches can delay velocity processing. No zero command is emitted on timeout.

Use metres, radians and seconds. Targets must have a unit quaternion in ROS x, y, z, w order and `header.frame_id` equal to `base_link` as configured. No TF lookup or target timestamp synchronization is performed. Keep the source current. Supply all required joints in one message. The node reorders positions by name and ignores unrelated joints.


---



## Parameters

Edit [the YAML](../cartesian_control/config/cartesian_control.yaml) before startup. Restart after changes.

| Parameter | Default | Meaning |
|---|---|---|
| `base_link`, `tip_link` | base_link, tool0 | Robot-specific reference and controlled links |
| `state_timeout` | 1.0 | Maximum feedback age in seconds since receipt |
| `rd_file`, `robot_description` | Empty | Absolute URDF path or expanded XML string, with XML taking precedence |
| `damping` | 0.03 | Positive regularization |
| `max_speed` | 0.5 | Additional speed bound in rad/s or m/s |
| `solver` | `least_squares` | Select `pinv` for iterative pseudoinverse IK |
| `iterations` | 150 | Maximum solver iterations or function evaluations |
| `secondary`, `first_joint_target` | false, 0.0 | Enable projected posture preference and specify the first coordinate target |


---



## Migration

Replace `custom_msg/CartesianCommand.x_target` and the unstamped IK transform with `PoseStamped`. Copy translation into position and rotation into orientation. Set the reference frame explicitly. The first-joint preference is now configured at startup. The feedback and output topic basenames are unchanged.


---



> ## IMPORTANT NOTES
>
> Outputs are one-shot references. A downstream controller must enforce command expiry, joint limits and collision constraints.
