"""Launch one configurable cartesian_control per robot namespace."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    """
    Expose topic remappings, namespace and the cartesian_control parameter file.

    Returns:
        Launch arguments and a single cartesian_control action using the installed configuration by default.
    """
    # Resolve default topics and the installed parameter file.
    topics = ['joint_states', 'cartesian_command', 'ik_command', 'joint_velocities', 'joint_command']
    config = PathJoinSubstitution([FindPackageShare('cartesian_control'), 'config', 'cartesian_control.yaml'])

    # Expose each relative topic as an independent launch argument.
    return LaunchDescription(
        [
            DeclareLaunchArgument('namespace', default_value=''),
            DeclareLaunchArgument('params_file', default_value=config),
            *[DeclareLaunchArgument(topic, default_value=topic) for topic in topics],
            Node(
                package='cartesian_control',
                executable='cartesian_control',
                namespace=LaunchConfiguration('namespace'),
                parameters=[LaunchConfiguration('params_file')],
                remappings=[(topic, LaunchConfiguration(topic)) for topic in topics],
                output='screen',
            ),
        ]
    )
