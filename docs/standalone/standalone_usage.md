# Standalone Usage

Use the numerical core without ROS. See [Architecture](../architecture.md), [ROS 2 Usage](../ros2-usage.md) and [Standalone Testing](standalone_testing.md).


---



## Table of Contents

- [Installation](#installation)
- [Python API](#python-api)
- [Important Notes](#important-notes)


---



## Installation

From the repository root in an unsourced Python 3.10+ shell, create an isolated environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./cartesian_control
```


---



## Python API

From the same environment, run this small numerical example.

```bash
python - <<'PY'
import numpy as np
from cartesian_control.core import Chain

xml = """<robot name="example">
  <link name="base"/><link name="tip"/>
  <joint name="slide" type="prismatic">
    <parent link="base"/><child link="tip"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" velocity="0.5" effort="1"/>
  </joint>
</robot>"""
chain = Chain(xml, 'base', 'tip')
seed = np.zeros(1)
target = np.eye(4)
target[0, 3] = 0.25
print(chain.names, chain.velocity(seed, target), chain.inverse(seed, target))
PY
```

Expect one joint named `slide`, a rate near 0.25 m/s and a position near 0.25 m. Supply NumPy arrays in `chain.names` order. `forward` returns the homogeneous base-to-tip transform and a geometric Jacobian with linear rows first. `velocity` accepts optional `damping`, `max_speed` and `first_joint_target`. `inverse` returns positions or `None` when the residual exceeds tolerance. Use radians for rotary axes and metres for slides.


---



> ## IMPORTANT NOTES
> Use `chain.inverse(seed, target, solver="pinv")` for iterative pseudoinverse IK. Both solvers return `None` on excessive residuals.
>
> Outputs are one-shot references. A downstream controller must enforce command expiry, joint limits and collision constraints.
