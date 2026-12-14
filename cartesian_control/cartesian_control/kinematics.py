"""Forward transforms, geometric Jacobians and base-frame pose errors."""

import numpy as np
from scipy.spatial.transform import Rotation

from .robot_model import Array, RobotModel


def geometric_jacobian(axes: list[tuple[str, Array, Array]], tool: Array) -> Array:
    """
    Resolve joint motion at a common endpoint.

    Args:
        axes: Joint types, unit axes and origins in base coordinates.
        tool: Final tool position in metres.

    Returns:
        Translational rows followed by angular rows.
    """
    # Evaluate all lever arms at the final tool position.
    jacobian = np.zeros((6, len(axes)))

    # Fill linear and angular rows in active joint order.
    for index, (kind, axis, origin) in enumerate(axes):
        if kind == 'prismatic':
            jacobian[:3, index] = axis
        else:
            jacobian[:3, index] = np.cross(axis, tool - origin)
            jacobian[3:, index] = axis
    return jacobian


def pose_error(current: Array, target: Array) -> Array:
    """
    Compute the shortest rotation and displacement in the base frame.

    Args:
        current: Current tool transform.
        target: Desired rigid transform.

    Returns:
        Translation and rotation-vector residual.
    """
    # Reject malformed homogeneous transforms before projecting orientation error.
    if target.shape != (4, 4) or not np.isfinite(target).all() or not np.allclose(target[3], [0, 0, 0, 1]):
        raise ValueError('Invalid target transform')

    # Check orthogonality and exclude reflections.
    rotation = target[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3)) or np.linalg.det(rotation) < 0:
        raise ValueError('Expected a proper rotation')

    # Express the relative rotation in the same frame as the geometric Jacobian.
    delta = Rotation.from_matrix(rotation @ current[:3, :3].T).as_rotvec()
    return np.r_[target[:3, 3] - current[:3, 3], delta]


class Kinematics(RobotModel):
    """Resolve tool geometry for a selected robot chain."""


    def forward(self, positions: Array) -> tuple[Array, Array]:
        """
        Compute tool pose and geometric Jacobian in the base frame.

        Args:
            positions: Active coordinates in chain order, in radians or metres.

        Returns:
            Homogeneous tool transform and six-row Jacobian, translation first.
        """
        # Validate feedback before applying any joint transforms.
        if (
            positions.shape != self.lower.shape
            or not np.isfinite(positions).all()
            or np.any(positions < self.lower)
            or np.any(positions > self.upper)
        ):
            raise ValueError('Invalid joint configuration')

        # Record each axis before applying its own joint motion.
        pose = np.eye(4)
        axes = []

        # Compose the parent transform and skip motion for fixed links.
        for joint in self.joints:
            pose = pose @ joint.origin
            if joint.kind == 'fixed':
                continue

            # Transform the local joint axis into the base frame.
            coordinate = positions[len(axes)]
            axis = pose[:3, :3] @ joint.axis
            axes.append((joint.kind, axis, pose[:3, 3].copy()))

            # Translate along a base-frame axis or rotate in the local joint frame.
            if joint.kind == 'prismatic':
                pose[:3, 3] += coordinate * axis
            else:
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(joint.axis * coordinate).as_matrix()

        # Evaluate the velocity map at the final tool origin.
        return pose, geometric_jacobian(axes, pose[:3, 3])
