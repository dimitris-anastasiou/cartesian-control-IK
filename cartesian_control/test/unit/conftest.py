"""Shared branched URDF for numerical arm tests."""

import pytest


@pytest.fixture
def model_xml() -> str:
    """
    Supply a robot with an unrelated branch and a fixed tool.

    Returns:
        Expanded URDF for the selected base and tip.
    """
    # Exercise both rotary and linear joint limits in one chain.
    return """<robot name="fixture">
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
