"""URDF joint constraints and directed chain selection."""

import math
from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray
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

class RobotModel:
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
