"""Check branch selection, model rejection and Jacobians."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cartesian_control.core import Chain


pytestmark = pytest.mark.unit


def test_geometry(model_xml: str) -> None:
    """
    Select the intended branch and differentiate both joint types at the offset tool.

    Args:
        model_xml: Branched test robot description.
    """
    # Verify the tool location and orientation analytically.
    chain = Chain(model_xml, 'base_link', 'tool0')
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


def test_invalid_model(model_xml: str) -> None:
    """
    Reject ambiguous branches, malformed axes, unsupported joints and invalid limits.

    Args:
        model_xml: Branched test robot description.
    """
    # Mutate one field of the selected chain per case.

    # Reject invalid links, joint definitions and limits.
    for before, after in [
        ('other', 'tool0'), ('0 0 2', '0 0'), ('0 0 2', '0 0 0'),
        ('revolute', 'floating'), ('lower="-2"', 'lower="4"'), ('velocity="0.3"', 'velocity="0"'),
        ('name="slide"', 'name="yaw"'),
    ]:
        with pytest.raises(ValueError):
            Chain(model_xml.replace(before, after), 'base_link', 'tool0')

    # Require a connected chain with active motion.
    for tip in ['other', 'missing']:
        with pytest.raises(ValueError):
            Chain(model_xml, 'base_link', tip)
