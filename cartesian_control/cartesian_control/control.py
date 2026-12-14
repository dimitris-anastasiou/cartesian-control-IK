"""Damped resolved-rate control and secondary posture objectives."""

import math

import numpy as np

from .kinematics import Kinematics, pose_error
from .robot_model import Array


def velocity(
    chain: Kinematics,
    positions: Array,
    target: Array,
    damping: float = 0.03,
    max_speed: float = 0.5,
    first_joint_target: float | None = None,
) -> Array:
    """
    Compute a damped resolved-rate command with unit proportional gain.

    Args:
        chain: Forward model and hardware limits.
        positions: Current active coordinates.
        target: Desired base-to-tool transform.
        damping: Positive singularity regularizer.
        max_speed: Additional per-axis speed ceiling in radians or metres per second.
        first_joint_target: Optional posture preference projected into the Jacobian null space.

    Returns:
        Speed-limited joint rates in chain order.
    """
    # Solve the regularized task-space system even at singular configurations.
    if not all(math.isfinite(value) and value > 0 for value in (damping, max_speed)):
        raise ValueError('Expected positive finite damping and speed')

    # Evaluate the current tool error and its local velocity map.
    pose, jacobian = chain.forward(positions)
    residual = pose_error(pose, target)

    # Solve in task space and map the result back to joint rates.
    rates = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * np.eye(6), residual)

    # Project the secondary objective with the undamped pseudoinverse.
    if first_joint_target is not None:
        if not math.isfinite(first_joint_target):
            raise ValueError('Invalid secondary objective')
        projector = np.eye(len(positions)) - np.linalg.pinv(jacobian) @ jacobian
        rates += projector[:, 0] * (first_joint_target - positions[0])

    # Suppress outward commands at a bound and scale the remaining vector uniformly.
    rates[(positions <= chain.lower) & (rates < 0)] = 0
    rates[(positions >= chain.upper) & (rates > 0)] = 0

    # Keep the most restrictive hardware or configured speed on each axis.
    speed_limits = np.minimum(max_speed, chain.speed)
    scale = max(1.0, np.max(np.abs(rates) / speed_limits))
    return rates / scale
