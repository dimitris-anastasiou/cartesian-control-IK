"""Launch one configurable Cartesian controller per robot namespace."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


# ----------------------------------------------------------------------------------------------
# Launch arguments and node configuration
# ----------------------------------------------------------------------------------------------

def generate_launch_description() -> LaunchDescription:
    """
    Expose topic remappings, namespace and the Cartesian controller parameter file.

    Returns:
        Launch arguments and a single Cartesian controller action using the installed configuration by default.
    """
    # Resolve default topics and the installed parameter file.
    interfaces = ['joint_states', 'cartesian_command', 'ik_command', 'joint_velocities', 'joint_command']
    config = PathJoinSubstitution([FindPackageShare('cartesian_control'), 'config', 'cartesian_control.yaml'])

    # Expose each relative interface as an independent launch argument.
    return LaunchDescription(
        [
            DeclareLaunchArgument('namespace', default_value=''),
            DeclareLaunchArgument('params_file', default_value=config),
            *[DeclareLaunchArgument(interface, default_value=interface) for interface in interfaces],
            Node(
                package='cartesian_control',
                executable='cartesian_control',
                namespace=LaunchConfiguration('namespace'),
                parameters=[LaunchConfiguration('params_file')],
                remappings=[(interface, LaunchConfiguration(interface)) for interface in interfaces],
                output='screen',
            ),
        ]
    )
