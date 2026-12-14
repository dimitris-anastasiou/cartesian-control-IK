"""Bounded iterative and least-squares inverse kinematics."""

import numpy as np
from scipy.optimize import least_squares

from .kinematics import Kinematics, pose_error
from .robot_model import Array


def inverse(
    chain: Kinematics, seed: Array, target: Array, iterations: int = 150, solver: str = 'least_squares',
) -> Array | None:
    """
    Find a local bounded IK solution from the current configuration.

    Args:
        chain: Forward model and hardware limits.
        seed: Initial joint positions in chain order.
        target: Desired base-to-tool transform.
        iterations: Maximum iterations or least-squares function evaluations.
        solver: Select least_squares or pinv.

    Returns:
        Validated positions or None if either residual exceeds tolerance.
    """
    # Check the starting pose before entering the solver.
    chain.forward(seed)
    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError('Expected a positive evaluation budget')

    # Apply the original Jacobian pseudoinverse update with a finite budget.
    if solver == 'pinv':
        positions = np.array(seed, dtype=float)

        # Project each update into the admissible joint interval.
        for _ in range(iterations):
            pose, jacobian = chain.forward(positions)
            residual = pose_error(pose, target)
            positions = np.clip(positions + np.linalg.pinv(jacobian) @ residual, chain.lower, chain.upper)

            # Test the last update too, including a one-step solution.
            remaining = pose_error(chain.forward(positions)[0], target)
            if np.linalg.norm(remaining[:3]) <= 1e-4 and np.linalg.norm(remaining[3:]) <= 1e-3:
                return positions
        return None
    if solver != 'least_squares':
        raise ValueError('Unknown IK solver')

    # Optimize translation and rotation residuals together.
    solution = least_squares(
        lambda positions: pose_error(chain.forward(positions)[0], target),
        seed, bounds=(chain.lower, chain.upper), max_nfev=iterations,
    )

    # Convergence alone does not establish reachability.
    if np.linalg.norm(solution.fun[:3]) > 1e-4 or np.linalg.norm(solution.fun[3:]) > 1e-3:
        return None
    return solution.x
