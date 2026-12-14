# `cartesian_control` ROS 2 Testing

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

From the same shell, select the graph test alone or the complete integration level.

```bash
colcon test --packages-select cartesian_control --event-handlers console_direct+ --pytest-args ' -k' test_graph
colcon test-result --verbose
colcon test --packages-select cartesian_control --event-handlers console_direct+ --pytest-args ' -m' integration ' -ra' ' --setup-show'
colcon test-result --verbose
```

List the collected tests without running them.

```bash
python3 -m pytest src/cartesian-control-IK/cartesian_control/test --collect-only
```

Inspect `--setup-show` for fixture setup and `-ra` for skips. An empty selection fails collection. Use `-m unit` for isolated cases and `-m integration` for software interfaces.

| Test file | Checks |
| --- | --- |
| `unit/test_geometry.py` | Branch selection, model rejection and Jacobians |
| `unit/test_control.py` | Inverse solutions, velocity limits and secondary motion |
| `integration/test_graph.py` | External URDF, remapped feedback and command outputs |


---



## Coverage

In the same Bash shell, start from the workspace root. The temporary Python startup hook enables coverage in pytest and its launched ROS processes. The source filter selects the installed numerical modules and `node.py`. It excludes test code, generated bindings, launch files and dependencies.

```bash
coverage_dir="$(mktemp -d)"
export COVERAGE_FILE="$coverage_dir/.coverage"
cat > "$coverage_dir/ros.ini" <<'CONFIG'
[run]
parallel = true
branch = true
include =
    */cartesian_control/core.py
    */cartesian_control/robot_model.py
    */cartesian_control/kinematics.py
    */cartesian_control/control.py
    */cartesian_control/inverse.py
    */cartesian_control/node.py
CONFIG
echo 'import coverage; coverage.process_startup()' > "$coverage_dir/sitecustomize.py"
COVERAGE_PROCESS_START="$coverage_dir/ros.ini" PYTHONPATH="$coverage_dir:$PYTHONPATH" \
    python3 -m pytest -v -ra --setup-show src/cartesian-control-IK/cartesian_control/test
python3 -m coverage combine "$coverage_dir"
python3 -m coverage report -m
python3 -m coverage html
python3 -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> Confirm all listed modules report executed lines. A standalone core report cannot establish ROS message delivery.
> The graph test uses a one-axis URDF and does not exercise physical actuators.
