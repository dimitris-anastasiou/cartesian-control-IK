"""Check inverse solutions, velocity limits and secondary motion."""

import numpy as np
import pytest

from cartesian_control.core import Chain


pytestmark = pytest.mark.unit


def test_solver(model_xml: str) -> None:
    """
    Recover a reachable target and reject an unreachable translation.

    Args:
        model_xml: Branched test robot description.
    """
    # Generate a reference pose and solve from a distinct seed.
    chain = Chain(model_xml, 'base_link', 'tool0')
    seed = np.array([0.0, 0.1])
    target = chain.forward(np.array([0.6, 0.5]))[0]
    np.testing.assert_allclose(chain.inverse(seed, target), [0.6, 0.5], atol=1e-5)
    np.testing.assert_allclose(chain.inverse(seed, target, solver='pinv'), [0.6, 0.5], atol=1e-4)
    with pytest.raises(ValueError):
        chain.inverse(seed, target, solver='invalid')

    # Check the speed ceiling on both active joints.
    rates = chain.velocity(seed, target, first_joint_target=0.5)
    assert np.all(rates > 0) and np.all(rates <= chain.speed + 1e-12)

    # Verify bounded reach and outward velocity suppression.
    target[0, 3] = 10
    assert chain.inverse(seed, target) is None
    assert chain.inverse(seed, target, iterations=2, solver='pinv') is None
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


def test_redundancy(model_xml: str) -> None:
    """
    Preserve the primary task when two continuous axes coincide.

    Args:
        model_xml: Branched test robot description.
    """
    # Replace the slide by a second coaxial rotary joint.
    xml = model_xml.replace('revolute', 'continuous').replace('prismatic', 'continuous')
    chain = Chain(xml.replace('axis xyz="1 0 0"', 'axis xyz="0 0 1"'), 'base_link', 'tool0')
    pose, jacobian = chain.forward(np.zeros(2))
    rates = chain.velocity(np.zeros(2), pose, first_joint_target=0.2)
    assert rates[0] > 0
    np.testing.assert_allclose(jacobian @ rates, 0, atol=1e-10)
