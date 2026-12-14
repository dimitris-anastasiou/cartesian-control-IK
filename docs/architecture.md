# Architecture

`cartesian_control.core` contains the numerical algorithm. `cartesian_control.node` translates ROS messages, validates feedback and publishes results. See [ROS 2 Usage](ros2-usage.md), [Standalone Usage](standalone/standalone_usage.md), [ROS 2 Testing](testing.md) and [Standalone Testing](standalone/standalone_testing.md).


---



## Table of Contents

- [Model](#model)
- [Differential control](#differential-control)
- [Inverse kinematics](#inverse-kinematics)
- [Important Notes](#important-notes)


---



## Model

`core.Chain` parses expanded URDF and traces the tip back to the base by child link. Each fixed transform is applied before its joint motion. The active order excludes fixed joints and retains revolute, continuous and prismatic joints. Mimic and multi-axis joints on the selected path are unsupported.


---



## Differential control

For a rotary axis $a$ at base-frame point $p$ and tool position $t$, the Jacobian column is $[a × (t-p), a]$ stacked vertically. Prismatic columns are $[a, 0]$. The error $e$ stacks target minus current position with the rotation vector of the target orientation times the inverse current orientation.

The unit-gain rate is $J^T(JJ^T + λ^2 I)^{-1}e$, computed with a linear solve. Positive $λ$ damps singular directions. The optional posture term projects the first coordinate error with $I-J^+J$. Joint bounds suppress outward motion at a limit. A common scale enforces URDF velocity and configured speed ceilings.


---



## Inverse kinematics

`core.Chain` combines joint parsing in `robot_model.py`, transforms and Jacobians in `kinematics.py`, velocity control in `control.py` and local solvers in `inverse.py`. The `pinv` option uses the original Jacobian pseudoinverse update, clipped to joint bounds. Both methods start at measured feedback and stop within a fixed budget.

By default, SciPy bounded least squares minimizes the stacked residual from the current posture. A solution must reach 0.1 mm translation and 0.001 rad rotation tolerances. The evaluation budget bounds the local search. Failure does not prove that a goal is globally unreachable.


---



> ## IMPORTANT NOTES
>
> Outputs are one-shot references. A downstream controller must enforce command expiry, joint limits and collision constraints.
