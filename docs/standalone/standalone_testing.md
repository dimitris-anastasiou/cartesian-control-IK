# `cartesian_control` Standalone Testing

Check the [Python API](standalone_usage.md) and [equations](../architecture.md) without ROS. See [ROS testing](../testing.md) for message transport.


---



## Table of Contents

- [Setup](#setup)
- [Software Tests](#software-tests)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

From the repository root in the [standalone environment](standalone_usage.md#installation), reinstall after source changes.

```bash
python -m pip install ./cartesian_control pytest coverage
```


---



## Software Tests

In the same environment, run the suite, select the geometry test or list the cases.

```bash
python -m pytest -v -ra --setup-show cartesian_control/test/unit
python -m pytest cartesian_control/test/unit/test_geometry.py::test_geometry
python -m pytest cartesian_control/test/unit --collect-only
```

Inspect `--setup-show` for fixture setup and `-ra` for skips. An empty selection fails collection. The standalone suite runs only unit tests.

| Test file | Checks |
| --- | --- |
| `unit/test_geometry.py` | Branch selection, model rejection and Jacobians |
| `unit/test_control.py` | Inverse solutions, velocity limits and secondary motion |


---



## Coverage

From the same shell, measure statements and branches in the installed numerical modules listed in the filter. The filter excludes the ROS adapter, tests and generated files.

```bash
coverage run --branch --include="*/cartesian_control/core.py,*/cartesian_control/robot_model.py,*/cartesian_control/kinematics.py,*/cartesian_control/control.py,*/cartesian_control/inverse.py" -m pytest -v -ra --setup-show cartesian_control/test/unit
coverage report -m
coverage html
python -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> These checks exercise only the numerical API. ROS transport and physical robot behavior require separate validation.
