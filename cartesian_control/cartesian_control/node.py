"""Translate frame-checked ROS poses into named velocity and IK outputs."""

import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState

from .core import Array, Chain


# ----------------------------------------------------------------------------------------------
# Feedback and target handling
# ----------------------------------------------------------------------------------------------

class Controller(Node):
    """Compute one velocity or position reference per target message."""


    def __init__(self) -> None:
        """
        Load one expanded robot description and declare relative interfaces.
        """
        # Prefer supplied XML over a local URDF path.
        super().__init__('cartesian_control')
        parameter = self.declare_parameter
        description = parameter('robot_description', '').value
        filename = parameter('rd_file', '').value
        if not description and not filename:
            raise ValueError('Set rd_file or robot_description to an expanded URDF')

        # Resolve the selected chain from the configured description.
        self.base = parameter('base_link', 'base_link').value
        tip = parameter('tip_link', 'tool0').value
        self.chain = Chain(description or Path(filename).read_text(), self.base, tip)

        # Validate the feedback age and solver settings at startup.
        self.timeout = parameter('state_timeout', 1.0).value
        self.damping = parameter('damping', 0.03).value
        self.speed = parameter('max_speed', 0.5).value
        self.solver = parameter('solver', 'least_squares').value
        if self.solver not in ('pinv', 'least_squares'):
            raise ValueError('Unknown IK solver')
        self.iterations = parameter('iterations', 150).value

        # Activate the optional posture objective only when requested.
        secondary = parameter('secondary', False).value
        preference = parameter('first_joint_target', 0.0).value
        self.preference = preference if secondary else None

        # Reject invalid controller settings before opening the command channels.
        limits = (self.timeout, self.damping, self.speed)
        if self.iterations <= 0 or not all(math.isfinite(value) and value > 0 for value in limits):
            raise ValueError('Invalid solver budget, feedback timeout, damping or speed')

        # Connect the feedback stream and separate command channels.
        self.snapshot = None
        self.rates = self.create_publisher(JointState, 'joint_velocities', 1)
        self.positions = self.create_publisher(JointState, 'joint_command', 1)

        # Keep only the latest pending command on each input.
        self.create_subscription(JointState, 'joint_states', self.on_state, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, 'cartesian_command', self.on_velocity, 1)
        self.create_subscription(PoseStamped, 'ik_command', self.on_inverse, 1)


    # ----------------------------------------------------------------------------------------------
    # Joint feedback and target validation
    # ----------------------------------------------------------------------------------------------

    def on_state(self, state: JointState) -> None:
        """
        Reorder joint feedback and invalidate malformed snapshots.

        Args:
            state: Named positions in radians or metres.
        """
        # Require one unambiguous position for each active joint.
        self.snapshot = None
        if len(state.name) != len(state.position) or len(set(state.name)) != len(state.name):
            return

        # Reorder measurements and check the model bounds before caching feedback.
        try:
            positions = np.array([state.position[state.name.index(name)] for name in self.chain.names])
            self.chain.forward(positions)
        except ValueError:
            return

        # Timestamp the accepted snapshot with a monotonic clock.
        self.snapshot = (time.monotonic(), positions)


    def _inputs(self, message: PoseStamped) -> tuple[Array, Array]:
        """
        Validate feedback age and convert a ROS pose to a homogeneous transform.

        Args:
            message: Desired tool pose in the configured base frame.

        Returns:
            Current positions and target matrix, or raises ValueError on invalid input.
        """
        # Reject missing feedback and frame mismatches before entering the solver.
        if self.snapshot is None or time.monotonic() - self.snapshot[0] > self.timeout:
            raise ValueError('Missing or stale joint feedback')
        if message.header.frame_id != self.base:
            raise ValueError('Expected target in ' + self.base)

        # Convert ROS scalar-last quaternion order and preserve translation in metres.
        orientation = message.pose.orientation
        quaternion = [orientation.x, orientation.y, orientation.z, orientation.w]
        if not math.isclose(np.linalg.norm(quaternion), 1.0, abs_tol=1e-4):
            raise ValueError('Expected a unit quaternion')

        # Build the base-to-tool transform for the numerical core.
        position = message.pose.position
        target = np.eye(4)
        target[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
        target[:3, 3] = position.x, position.y, position.z
        return self.snapshot[1], target


    # ----------------------------------------------------------------------------------------------
    # Command publication
    # ----------------------------------------------------------------------------------------------

    def on_velocity(self, message: PoseStamped) -> None:
        """
        Publish one resolved-rate reference for a valid target.

        Args:
            message: Cartesian target in the configured base frame.
        """
        # Use the latest validated state for this command only.
        try:
            positions, target = self._inputs(message)
            rates = self.chain.velocity(positions, target, self.damping, self.speed, self.preference)
        except ValueError as error:
            self.get_logger().warning(str(error))
            return

        # Preserve active joint order in the outgoing velocity array.
        result = JointState(name=self.chain.names, velocity=rates.tolist())
        result.header.stamp = self.get_clock().now().to_msg()
        self.rates.publish(result)


    def on_inverse(self, message: PoseStamped) -> None:
        """
        Publish a joint position reference only for a verified IK solution.

        Args:
            message: Requested tool pose in the configured base frame.
        """
        # Seed the local search from measured positions.
        try:
            positions, target = self._inputs(message)
            solution = self.chain.inverse(positions, target, self.iterations, self.solver)
        except ValueError as error:
            self.get_logger().warning(str(error))
            return

        # Suppress unresolved targets and solutions based on expired feedback.
        if solution is None or time.monotonic() - self.snapshot[0] > self.timeout:
            self.get_logger().warning('No current IK solution')
            return

        # Publish the verified joint positions in chain order.
        result = JointState(name=self.chain.names, position=solution.tolist())
        result.header.stamp = self.get_clock().now().to_msg()
        self.positions.publish(result)


# ----------------------------------------------------------------------------------------------
# Node lifecycle
# ----------------------------------------------------------------------------------------------

def main() -> None:
    """
    Serialize feedback and commands on one ROS executor.
    """
    # Release the node on interruption or normal shutdown.
    rclpy.init()
    node = Controller()
    try:
        # Process feedback and solve commands in arrival order.
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
