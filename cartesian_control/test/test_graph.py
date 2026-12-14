"""Check the installed launch file and both command channels on a real ROS graph."""

import signal
import subprocess
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState


# ----------------------------------------------------------------------------------------------
# Installed node integration
# ----------------------------------------------------------------------------------------------

def test_graph(tmp_path: Path) -> None:
    """
    Load an external URDF and verify velocity and position references.

    Args:
        tmp_path: Temporary directory for the robot description and launch parameters.
    """
    # Use one linear axis with a known analytical solution.
    model = tmp_path / 'arm.urdf'
    model.write_text("""<robot name="fixture">
        <link name="base_link"/><link name="tool0"/>
        <joint name="slide" type="prismatic">
            <parent link="base_link"/><child link="tool0"/>
            <limit lower="-1" upper="1" velocity="1" effort="1"/>
        </joint>
    </robot>""")
    config = tmp_path / 'params.yaml'
    config.write_text(f'/**:\n  ros__parameters:\n    rd_file: "{model}"\n')

    # Create a namespaced feedback source and two independent output subscribers.
    rclpy.init()
    probe = Node('probe', namespace='/demo')
    feedback = probe.create_publisher(JointState, 'feedback', 10)
    control = probe.create_publisher(PoseStamped, 'cartesian_command', 10)
    inverse = probe.create_publisher(PoseStamped, 'ik_command', 10)
    positions, rates = [], []
    probe.create_subscription(JointState, 'joint_velocities', rates.append, 10)
    probe.create_subscription(JointState, 'joint_command', positions.append, 10)

    # Exercise installed launch substitutions and remappings.
    process = subprocess.Popen([
        'ros2', 'launch', 'cartesian_control', 'cartesian_control.launch.py',
        'namespace:=demo', 'joint_states:=feedback', f'params_file:={config}',
    ], start_new_session=True)
    try:
        # Publish a reachable translation during graph discovery.
        goal = PoseStamped()
        goal.header.frame_id = 'base_link'
        goal.pose.orientation.w = 1.0
        goal.pose.position.x = 0.25
        deadline = time.monotonic() + 25

        # Repeat volatile inputs until discovery completes and the expected outputs arrive.
        while not positions or not rates:
            assert process.poll() is None and time.monotonic() < deadline
            feedback.publish(JointState(name=['slide'], position=[0.0]))
            control.publish(goal)
            inverse.publish(goal)
            rclpy.spin_once(probe, timeout_sec=0.1)

        # Check output order, bounded positive rate and IK accuracy.
        assert rates[0].name == positions[0].name == ['slide']
        assert 0.0 < rates[0].velocity[0] <= 0.25
        assert abs(positions[0].position[0] - 0.25) < 1e-4
    finally:
        # Release the ROS context and stop the launched process group.
        probe.destroy_node()
        rclpy.shutdown()
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=15)
