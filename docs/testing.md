# ROS 2 Testing

Check the [ROS interface](ros2-usage.md) alongside the [numerical tests](standalone/standalone_testing.md). See [architecture](architecture.md) for state conventions.


---



## Table of Contents

- [Setup](#setup)
- [Software Tests](#software-tests)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

After the [Jazzy build](../README.md#building-the-package), use a shell with no active virtual environment and an unused ROS domain. No robot or simulator is required.

```bash
cd ~/cartesian_control_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=47
sudo apt-get install -y python3-pytest python3-coverage
```


---



## Software Tests

In the sourced workspace root, run all package tests and inspect the results.

```bash
colcon test --packages-select cartesian_control --event-handlers console_direct+
colcon test-result --verbose
```

Select the graph test alone from the same shell.

```bash
colcon test --packages-select cartesian_control --event-handlers console_direct+ --pytest-args ' -k' test_graph
colcon test-result --verbose
```

List the collected tests without running them.

```bash
python3 -m pytest src/cartesian-control-IK/cartesian_control/test --collect-only
```

| Test file | Checks |
| --- | --- |
| `test_core.py` | URDF branch selection, finite-difference Jacobians, task-space bounds, secondary motion and IK residuals |
| `test_graph.py` | External URDF, namespaced topics, remapped feedback and velocity and IK outputs |


---



## Coverage

In the same sourced workspace, collect Python coverage in the pytest process. The source filter includes `core.py`. It excludes tests, launch files and generated message bindings.

```bash
python3 -m coverage run --branch --include="*/cartesian_control/core.py" -m pytest -v src/cartesian-control-IK/cartesian_control/test
python3 -m coverage report -m
python3 -m coverage html
python3 -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> The launch test checks the installed node via ROS traffic. The node subprocess is outside this coverage report. An empty selection or discovery timeout is not a passing run.
