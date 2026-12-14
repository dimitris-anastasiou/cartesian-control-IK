"""URDF serial-chain geometry, differential Cartesian control and numerical IK."""

import math
from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


Array = NDArray[np.float64]


# ----------------------------------------------------------------------------------------------
# URDF model
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Joint:
    """Parent-to-joint transform and motion axis in the local joint frame."""

    name: str
    kind: str
    origin: Array
    axis: Array
    lower: float
    upper: float
    speed: float


def _vector(text: str) -> Array:
    """
    Parse a URDF triple.

    Args:
        text: Space-separated coordinates.

    Returns:
        Three finite coordinates.
    """
    # Reject incomplete origins and axes before building transforms.
    values = np.array(text.split(), dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError('Expected a finite coordinate triple')
    return values


def _joint(element: ElementTree.Element) -> Joint:
    """
    Parse one independent fixed, revolute, continuous or prismatic joint.

    Args:
        element: Selected URDF joint element.

    Returns:
        Normalized joint geometry with position and speed limits.
    """
    # Interpret URDF roll, pitch and yaw as fixed-axis rotations.
    name = element.attrib['name']
    kind = element.attrib['type']
    origin = np.eye(4)

    # Apply the optional origin transform before joint motion.
    for frame in element.findall('origin'):
        origin[:3, 3] = _vector(frame.get('xyz', '0 0 0'))
        origin[:3, :3] = Rotation.from_euler('xyz', _vector(frame.get('rpy', '0 0 0'))).as_matrix()

    # Keep fixed tool offsets without adding a joint coordinate.
    if kind == 'fixed':
        return Joint(name, kind, origin, np.zeros(3), 0, 0, 0)

    # Only independent single-axis joints contribute coordinates.
    if kind not in ('revolute', 'continuous', 'prismatic') or element.find('mimic') is not None:
        raise ValueError(f'Unsupported joint {name}')

    # Use the URDF default positive x-axis when no axis is specified.
    axis_element = element.find('axis')
    axis = _vector(axis_element.attrib['xyz'] if axis_element is not None else '1 0 0')
    norm = np.linalg.norm(axis)
    limit = element.find('limit')
    if not math.isfinite(norm) or norm == 0 or limit is None:
        raise ValueError(f'Invalid axis or missing limits for {name}')

    # Continuous coordinates are unbounded and retain the feedback winding.
    lower, upper = -np.inf, np.inf
    if kind != 'continuous':
        lower, upper = float(limit.attrib['lower']), float(limit.attrib['upper'])
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError(f'Invalid bounds for {name}')

    # Read the velocity limit independently of position bounds.
    speed = float(limit.attrib['velocity'])
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError(f'Invalid velocity limit for {name}')
    return Joint(name, kind, origin, axis / norm, lower, upper, speed)


# ----------------------------------------------------------------------------------------------
# Serial kinematics
# ----------------------------------------------------------------------------------------------

class Chain:
    """Select a unique directed base-to-tip chain from expanded URDF XML."""


    def __init__(self, xml: str, base: str, tip: str) -> None:
        """
        Resolve joints by tracing the tool back to the base.

        Args:
            xml: Expanded robot description.
            base: Reference link for target poses.
            tip: Controlled link, including fixed tool offsets.
        """
        # Index by child link so unrelated branches cannot change chain selection.
        parents = {}

        # Reject duplicate parent definitions before tracing the requested tip.
        for joint in ElementTree.fromstring(xml).findall('joint'):
            child = joint.find('child').attrib['link']
            if child in parents:
                raise ValueError('Multiple parents for a link')
            parents[child] = joint

        # Detect disconnected targets and cycles before reversing the ancestry.
        reverse = []
        visited = set()

        # Walk backward until the selected base is reached.
        while tip != base:
            if tip not in parents or tip in visited:
                raise ValueError('No directed base-to-tip chain')
            visited.add(tip)
            reverse.append(_joint(parents[tip]))
            tip = parents[tip].find('parent').attrib['link']

        # Reverse the traversal to recover the forward multiplication order.
        self.joints = reverse[::-1]

        # Store active coordinates in base-to-tool order.
        active = [joint for joint in self.joints if joint.kind != 'fixed']
        self.names = [joint.name for joint in active]
        if not active or len(set(self.names)) != len(active):
            raise ValueError('Expected unique active joints')
        self.lower = np.array([joint.lower for joint in active])
        self.upper = np.array([joint.upper for joint in active])
        self.speed = np.array([joint.speed for joint in active])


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

        # Evaluate all lever arms at the final tool position.
        jacobian = np.zeros((6, len(axes)))

        # Fill linear and angular rows in active joint order.
        for index, (kind, axis, origin) in enumerate(axes):
            if kind == 'prismatic':
                jacobian[:3, index] = axis
            else:
                jacobian[:3, index] = np.cross(axis, pose[:3, 3] - origin)
                jacobian[3:, index] = axis
        return pose, jacobian


    # ----------------------------------------------------------------------------------------------
    # Pose control
    # ----------------------------------------------------------------------------------------------

    @staticmethod
    def _error(current: Array, target: Array) -> Array:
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
        # Solve the regularized task-space system even at singular configurations.
        if not all(math.isfinite(value) and value > 0 for value in (damping, max_speed)):
            raise ValueError('Expected positive finite damping and speed')

        # Evaluate the current tool error and its local velocity map.
        pose, jacobian = self.forward(positions)
        residual = self._error(pose, target)

        # Solve in task space and map the result back to joint rates.
        rates = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * np.eye(6), residual)

        # Project the secondary objective with the undamped pseudoinverse.
        if first_joint_target is not None:
            if not math.isfinite(first_joint_target):
                raise ValueError('Invalid secondary objective')
            projector = np.eye(len(positions)) - np.linalg.pinv(jacobian) @ jacobian
            rates += projector[:, 0] * (first_joint_target - positions[0])

        # Suppress outward commands at a bound and scale the remaining vector uniformly.
        rates[(positions <= self.lower) & (rates < 0)] = 0
        rates[(positions >= self.upper) & (rates > 0)] = 0

        # Keep the most restrictive hardware or configured speed on each axis.
        speed_limits = np.minimum(max_speed, self.speed)
        scale = max(1.0, np.max(np.abs(rates) / speed_limits))
        return rates / scale


    def inverse(self, seed: Array, target: Array, iterations: int = 150) -> Array | None:
        """
        Find a local bounded IK solution from the current configuration.

        Args:
            seed: Initial joint positions in chain order.
            target: Desired base-to-tool transform.
            iterations: Maximum least-squares function evaluations.

        Returns:
            Validated positions or None if either residual exceeds tolerance.
        """
        # Check the starting pose before entering the solver.
        self.forward(seed)
        if not isinstance(iterations, int) or iterations <= 0:
            raise ValueError('Expected a positive evaluation budget')

        # Optimize translation and rotation residuals together.
        solution = least_squares(
            lambda positions: self._error(self.forward(positions)[0], target),
            seed, bounds=(self.lower, self.upper), max_nfev=iterations,
        )

        # Convergence alone does not establish reachability.
        if np.linalg.norm(solution.fun[:3]) > 1e-4 or np.linalg.norm(solution.fun[3:]) > 1e-3:
            return None
        return solution.x
