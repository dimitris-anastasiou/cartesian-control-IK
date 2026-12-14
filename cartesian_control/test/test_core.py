"""Check serial-chain geometry and bounded task-space control independently of ROS."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cartesian_control.core import Chain


MODEL = """<robot name="fixture">
    <link name="base_link"/><link name="other"/><link name="elbow"/><link name="wrist"/><link name="tool0"/>
    <joint name="branch" type="fixed"><parent link="base_link"/><child link="other"/></joint>
    <joint name="yaw" type="revolute">
        <parent link="base_link"/><child link="elbow"/><axis xyz="0 0 2"/>
        <limit lower="-2" upper="2" velocity="0.3" effort="1"/>
    </joint>
    <joint name="slide" type="prismatic">
        <parent link="elbow"/><child link="wrist"/><axis xyz="1 0 0"/>
        <limit lower="0" upper="1" velocity="0.4" effort="1"/>
    </joint>
    <joint name="tool" type="fixed">
        <parent link="wrist"/><child link="tool0"/><origin xyz="1 0 0" rpy="0 0 0.1"/>
    </joint>
</robot>"""


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------

def test_geometry() -> None:
    """
    Select the intended branch and differentiate both joint types at the offset tool.
    """
    # Verify the tool location and orientation analytically.
    chain = Chain(MODEL, 'base_link', 'tool0')
    assert chain.names == ['yaw', 'slide']
    positions = np.array([np.pi / 2, 0.25])
    pose, jacobian = chain.forward(positions)
    np.testing.assert_allclose(pose[:3, 3], [0, 1.25, 0], atol=1e-12)
    np.testing.assert_allclose(pose[:3, :3], Rotation.from_euler('z', np.pi / 2 + 0.1).as_matrix())

    # Compare the geometric Jacobian to base-frame central differences.
    for index, delta in enumerate(np.eye(2) * 1e-6):
        plus = chain.forward(positions + delta)[0]
        minus = chain.forward(positions - delta)[0]
        angular = Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec()
        numeric = np.r_[plus[:3, 3] - minus[:3, 3], angular] / 2e-6
        np.testing.assert_allclose(jacobian[:, index], numeric, atol=1e-8)


def test_invalid_model() -> None:
    """
    Reject ambiguous branches, malformed axes, unsupported joints and invalid limits.
    """
    # Mutate one field of the selected chain per case.

    # Reject invalid links, joint definitions and limits.
    for before, after in [
        ('other', 'tool0'), ('0 0 2', '0 0'), ('0 0 2', '0 0 0'),
        ('revolute', 'floating'), ('lower="-2"', 'lower="4"'), ('velocity="0.3"', 'velocity="0"'),
        ('name="slide"', 'name="yaw"'),
    ]:
        with pytest.raises(ValueError):
            Chain(MODEL.replace(before, after), 'base_link', 'tool0')

    # Require a connected chain with active motion.
    for tip in ['other', 'missing']:
        with pytest.raises(ValueError):
            Chain(MODEL, 'base_link', tip)


# ----------------------------------------------------------------------------------------------
# Solver behavior
# ----------------------------------------------------------------------------------------------

def test_solver() -> None:
    """
    Recover a reachable target and reject an unreachable translation.
    """
    # Generate a reference pose and solve from a distinct seed.
    chain = Chain(MODEL, 'base_link', 'tool0')
    seed = np.array([0.0, 0.1])
    target = chain.forward(np.array([0.6, 0.5]))[0]
    np.testing.assert_allclose(chain.inverse(seed, target), [0.6, 0.5], atol=1e-5)
    rates = chain.velocity(seed, target, first_joint_target=0.5)
    assert np.all(rates > 0) and np.all(rates <= chain.speed + 1e-12)

    # Verify bounded reach and outward velocity suppression.
    target[0, 3] = 10
    assert chain.inverse(seed, target) is None
    assert chain.velocity(np.array([0., 1.]), target)[1] == 0

    # Exercise invalid solver inputs and malformed target transforms.
    with pytest.raises(ValueError):
        chain.forward(np.array([3., 0.]))
    with pytest.raises(ValueError):
        chain.inverse(seed, target, 0)
    with pytest.raises(ValueError):
        chain.velocity(seed, target, damping=0)
    with pytest.raises(ValueError):
        chain.velocity(seed, target, first_joint_target=np.nan)

    # Reject a malformed homogeneous matrix and a reflection.
    for invalid in (np.zeros((3, 3)), np.diag([-1., 1., 1., 1.])):
        with pytest.raises(ValueError):
            chain.velocity(seed, invalid)


def test_redundancy() -> None:
    """
    Preserve the primary task when two continuous axes coincide.
    """
    # Replace the slide by a second coaxial rotary joint.
    xml = MODEL.replace('revolute', 'continuous').replace('prismatic', 'continuous')
    chain = Chain(xml.replace('axis xyz="1 0 0"', 'axis xyz="0 0 1"'), 'base_link', 'tool0')
    pose, jacobian = chain.forward(np.zeros(2))
    rates = chain.velocity(np.zeros(2), pose, first_joint_target=0.2)
    assert rates[0] > 0
    np.testing.assert_allclose(jacobian @ rates, 0, atol=1e-10)
