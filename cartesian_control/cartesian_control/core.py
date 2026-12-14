"""Public serial chain API shared by standalone clients and the ROS adapter."""

from .control import velocity
from .inverse import inverse
from .kinematics import Kinematics
from .robot_model import Array as Array


class Chain(Kinematics):
    """Combine the selected kinematics with velocity control and inverse kinematics."""


    def velocity(
        self,
        positions: Array,
        target: Array,
        damping: float = 0.03,
        max_speed: float = 0.5,
        first_joint_target: float | None = None,
    ) -> Array:
        """
        Compute a damped resolved-rate command with unit proportional gain.

        Args:
            positions: Current active coordinates.
            target: Desired base-to-tool transform.
            damping: Positive singularity regularizer.
            max_speed: Additional per-axis speed ceiling in radians or metres per second.
            first_joint_target: Optional posture preference projected into the Jacobian null space.

        Returns:
            Speed-limited joint rates in chain order.
        """
        # Apply the controller to this chain's current geometry.
        return velocity(self, positions, target, damping, max_speed, first_joint_target)


    def inverse(self, seed: Array, target: Array, iterations: int = 150, solver: str = 'least_squares') -> Array | None:
        """
        Find a local bounded IK solution from the current configuration.

        Args:
            seed: Initial joint positions in chain order.
            target: Desired base-to-tool transform.
            iterations: Maximum iterations or least-squares function evaluations.
            solver: Select least_squares or pinv.

        Returns:
            Validated positions or None if either residual exceeds tolerance.
        """
        # Use the same bounds and tool frame for both methods.
        return inverse(self, seed, target, iterations, solver)
