# EECS 4421 Robotics Project — Technical Handoff

**Handoff date:** December 3, 2026  
**Environment:** Ubuntu 22.04 VM, ROS 2 Humble, Gazebo / Ignition 6.18, Python 3.10  
**Workspace:** `~/CPMR3/ros2_ws`  
**Project status:** Two fixed joint-space viewpoints and RGB-D capture have worked in prior runs. The timestamp-aligned collector has been installed and verified with stationary captures. The latest full multiview run again timed out waiting for the trajectory action result during the first movement to `view_2`. Do not assume the robot's current position after that cancellation; inspect it before issuing another goal.

---

## 1. Project objective and agreed scope

The project is an undergraduate EECS 4421 robotics project on **RGB-D-based obstacle / overhead-hazard observation and spatial clearance reasoning** in an indoor accessible-navigation scenario.

### Current agreed direction

- Develop and test in **simulation first**, rather than depending on the physical Kinova setup.
- Use a **simulated Kinova Gen3, 6 DoF**, with a wrist-mounted RGB-D camera.
- Use **predefined camera viewpoints**. The project is not intended to implement autonomous viewpoint search or a general-purpose motion planner.
- Capture RGB and depth observations at those fixed viewpoints, use the depth information for 3D/spatial reasoning, and assess whether the relevant obstacle / overhead-clearance region can be evaluated from the observations.
- A pretrained **MobileNet** approach replaced the earlier ViT direction in the reduced-scope plan. Existing MobileNet-related scripts are present, but their end-to-end performance and readiness have not been verified in the latest work.
- Keep the implementation within achievable undergraduate scope. Do not introduce MoveIt, an IK solver, autonomous viewpoint planning, or other new infrastructure unless a demonstrated requirement justifies it. The current robot movement is based on predefined joint configurations sent to the existing trajectory controller.

### Viewpoint decision already made

The user explicitly reaffirmed that the project should use **predefined viewpoints**. Do not ask again whether autonomous viewpoint selection is required. Do not redirect the project into developing IK or MoveIt.

The existing two fixed targets in `multiview_capture.py` are:

```python
VIEWPOINTS = [
    ("view_2", [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("view_1", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
]
```

Order is `joint_1` through `joint_6`. The two configurations differ only in `joint_1` by 0.2 rad (about 11.46 degrees). Whether the resulting images are sufficiently different still requires visual / geometric validation; do not equate a joint-angle difference with a proven useful camera-view difference.

### Proposal background and professor feedback

The original proposal title was **“Robotic Sensing and Spatial Reasoning for Overhead Hazard Detection in Accessible Indoor Navigation.”** The user prefers a plain, specific project title rather than an AI-sounding title that overemphasizes CV / transformer terminology.

Relevant scope history, kept separate from the current agreed implementation:

- The professor initially found the proposal difficult to follow and questioned whether a monocular / tuned ViT approach could establish depth and hazard categories, as well as how an optimal viewpoint would be quantified. The professor recommended simulation-first development with controllable ground truth.
- The original ViT direction was subsequently reduced to a pretrained MobileNet-based approach, alongside a simulated Kinova Gen3 and RGB-D camera.
- The user explicitly asked whether the MobileNet classifier could be removed. The professor asked how the Kinova arm would navigate around obstacles / hazards without it, in the context of robotics/planning concepts. This exchange should not be interpreted as an instruction to build autonomous viewpoint planning.
- The project scope was reduced after the user became a solo student; the professor accepted the scope-change request.
- Keep the current demonstrator specific: use the simulated scene, RGB-D observations, two predefined joint-space viewpoints, geometric / clearance reasoning, and only the MobileNet component that remains part of the agreed reduced scope. Do not invent a new autonomous planning requirement from the original proposal.

### Intended system behavior

1. Move to a predefined joint configuration.
2. Verify the trajectory result and confirm the joint state is at the target and stable.
3. Capture a synchronized RGB-D pair.
4. Repeat for the other predefined configuration.
5. Reconstruct / analyze the depth observations in a common coordinate frame and evaluate obstacle visibility / clearance.

The working project concept includes geometric assessment outcomes such as **clear / blocked / unresolved** and identifying when an additional predefined view is needed. Do not describe this as autonomous viewpoint planning.

---

## 2. Course deliverables and deadline corrections

The latest confirmed schedule is:

- **Robotics project presentation:** December 8, 2026.
- **Robotics final report and video:** December 8, 2026 by 11:59 PM.
- **December 11, 2026** is a final exam for a different course, not the robotics project deadline.

The user is working solo after the original project team members dropped; the professor accepted the user's scope-change request. Keep the project achievable and deadline-driven.

---

## 3. Required computing environment

Use only:

- Ubuntu 22.04
- ROS 2 Humble
- Existing course VM and workspace

Do not give ROS 2 Jazzy / Ubuntu 24.04 instructions.

Workspace:

```bash
cd ~/CPMR3/ros2_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
```

Gazebo / Ignition version previously reported: 6.18.0. The RGB-D camera uses the Ignition RGB-D sensor and `ogre2` renderer.

### Verified ROS package executable names

The user ran `ros2 pkg executables cpmr_ch12`; the verified list was:

```text
cpmr_ch12 clearance_assessment
cpmr_ch12 collect_rgbd
cpmr_ch12 mobilenet_viewpoint
cpmr_ch12 multiview_capture
cpmr_ch12 opencv_camera
cpmr_ch12 rgbd_clearance
cpmr_ch12 rgbd_cluster_inspection
cpmr_ch12 rgbd_depth_segments
cpmr_ch12 yolo_pose
```

**Important naming rule:**
- Source file: `collect_rgbd.py`
- ROS executable: `collect_rgbd`
- ROS node name: `/rgbd_collector`

Correct command:

```bash
ros2 run cpmr_ch12 collect_rgbd
```

Do not invent `ros2 run cpmr_ch12 rgbd_collector`. Always verify executable names with `ros2 pkg executables cpmr_ch12` or inspect `setup.py` before giving a ROS run command.

---

## 4. Simulation scene and camera details

Scene file inspected:

`~/CPMR3/ros2_ws/sim_worlds/kinova_occlusion_scene_003.sdf`

Verified SDF objects:

| Object | Centre (world metres) | Dimensions (metres) |
|---|---|---|
| `rgbd_validation_box` (black validation target) | `(2.0, 0.25, 1.474)` | `(0.4, 0.4, 0.4)` |
| `rgbd_occluder` (brown / reddish occluder) | `(1.0, 0.175, 1.474)` | `(0.15, 0.15, 0.4)` |

The box centres are separated by 1 m along world X. Their vertical extents are both 1.274–1.674 m.

Camera configuration previously inspected in `kinova_camera_world_plugin.urdf.xacro`:

- RGB image: 640 × 480
- Horizontal FOV: 1.047 rad (about 60 degrees)
- `fx = fy = 554.25469`
- `cx = 320.5`, `cy = 240.5`
- RGB topic: `/wrist_mounted_camera/image`
- Depth topic: `/wrist_mounted_camera/depth_image`
- Point cloud topic: `/wrist_mounted_camera/points`
- Camera info topic: `/wrist_mounted_camera/camera_info`
- Optical frame: `color_optical_frame`
- Parent frame: `camera_color_frame`
- Depth encoding observed: `32FC1`, NumPy `float32`, values in metres

ROS optical-frame convention: X right, Y down, Z forward. Be careful to transform camera-frame points using the matching camera pose at the image timestamp before comparing / merging different viewpoints.

Previously recorded transform/camera-pose calculations were for an earlier arm state and must be revalidated before use. Do not treat old camera poses as the current camera pose.

---

## 5. Relevant project files

Primary current files:

- `src/cpmr_ch12/cpmr_ch12/multiview_capture.py` — fixed viewpoint sequence, action client, synchronized RGB-D capture trigger.
- `src/cpmr_ch12/cpmr_ch12/collect_rgbd.py` — RGB-D collector, saves PNG / NPY / CSV metadata.
- `src/cpmr_ch12/cpmr_ch12/rgbd_clearance.py` — existing clearance reconstruction / processing.
- `src/cpmr_ch12/cpmr_ch12/rgbd_depth_segments.py` — depth segmentation / reconstruction.
- `src/cpmr_ch12/cpmr_ch12/rgbd_cluster_inspection.py` — point-cloud cluster inspection.
- `src/cpmr_ch12/cpmr_ch12/obstacle_geometry.py` — obstacle geometry and viewpoint comparison code.
- `src/cpmr_ch12/cpmr_ch12/mobilenet_viewpoint.py` — MobileNet viewpoint sufficiency prototype (not yet confirmed end-to-end).
- `src/cpmr_ch12/cpmr_ch12/prepare_mobilenet_dataset.py`
- `src/cpmr_ch12/consolidate_mobilenet_dataset.py`
- `src/cpmr_ch12/cpmr_ch12/clearance_assessment.py`
- `src/cpmr_ch12/cpmr_ch12/keyboard_teleop.py`
- `src/cpmr_ch12/setup.py`
- `src/cpmr_ch12/package.xml`

Simulation launch / model files previously used:

- `src/cpmr_ch12/launch/kortex_sim_kinova_occlusion.launch.py`
- `src/cpmr_ch12/launch/kortex_sim_kinova_occlusion_server.launch.py`
- `kinova_camera_world_plugin.urdf.xacro`
- `local_description/arms/gen3/6dof/ros2_controllers.yaml`
- `sim_worlds/kinova_occlusion_scene_003.sdf`

A previously used launch configuration was:

```bash
ros2 launch cpmr_ch12 kortex_sim_kinova_occlusion.launch.py \
  robot_type:=gen3 dof:=6 vision:=true sim_ignition:=true \
  sim_gazebo:=false use_sim_time:=true launch_rviz:=false \
  description_file:=~/CPMR3/ros2_ws/kinova_camera_world_plugin.urdf.xacro
```

Confirm the currently running simulation before assuming this exact launch is still active.

---

## 6. What is implemented and verified

### A. Robot / camera simulation

Previously verified in the user's environment:

- Simulated Kinova Gen3 6-DoF arm.
- `joint_state_broadcaster` active.
- `joint_trajectory_controller` active.
- `/joint_states` publishes.
- `/joint_trajectory_controller/follow_joint_trajectory` action server available.
- RGB, depth, camera-info and point-cloud topics publish.
- Camera sensor produces RGB and depth images.

### B. `multiview_capture.py`

The current script contains:

- `VIEWPOINTS` with `view_2 = [0.2, 0, 0, 0, 0, 0]` and `view_1 = [0, 0, 0, 0, 0, 0]`.
- ROS 2 native `ActionClient` for `FollowJointTrajectory`.
- `ReentrantCallbackGroup` assigned to the trajectory action client.
- A `MultiThreadedExecutor(num_threads=2)` spun in a background thread.
- Action goal acceptance and action-result status checks.
- Current joint feedback monitoring and stable-target check.
- Continuous-joint angular error normalization for joints 1, 4, and 6.
- A 60-second action-result wait timeout (changed from 20 seconds after repeated timeouts).
- A 15-second joint-state stable-target wait.
- RGB/depth pair synchronization and capture service call.

The script/package was built successfully:

```bash
colcon build --packages-select cpmr_ch12 --symlink-install
```

### C. Trajectory behavior — important intermittent issue

The trajectory controller can execute the specified goal:

- `joint_trajectory_controller` package version reported: `2.54.1`.
- The controller uses `use_sim_time: True`.
- The action server is `/joint_trajectory_controller/follow_joint_trajectory`.
- A direct CLI `ros2 action send_goal ... --feedback` test for target `[0.2, 0, 0, 0, 0, 0]` returned:

```text
Result:
  error_code: 0
  error_string: Goal successfully reached!
Goal finished with status: SUCCEEDED
```

- `keyboard_teleop` was found running as a competing action client (PID 88728) and stopped. Afterward `ros2 action info` reported zero other clients and one controller action server.
- Increasing the Python client action-result timeout from 20 to 60 seconds allowed two multiview runs to complete successfully. In those runs, each movement's action result took about 51 seconds after goal acceptance.
- A later multiview run again timed out after 60 seconds on movement to `view_2`, requested cancellation, and exited. Thus the timeout is **intermittent / unresolved**, not permanently fixed.
- Changing the action client to `ReentrantCallbackGroup` did not by itself resolve the timeout.
- A previous controller-state sample during an interrupted trajectory showed reference and actual positions matching at an intermediate position, not the target. That sample was after cancellation and does not establish the cause.
- `/clock` arrival rate measured with `ros2 topic hz --wall-time /clock` was roughly 80–98 Hz. This is a topic arrival rate, **not** a direct RTF measurement. Do not claim the RTF has been established.

Successful complete multiview run logs were observed earlier:

1. One run found the arm already at `view_2`, captured `frame_000008` (24.3% valid depth), moved to `view_1`, got action success + stable joint state, captured `frame_000009` (22.6%), and completed.
2. A deliberate retest moved from all-zero to `view_2` `[0.2,0,0,0,0,0]`, got action success + stable joint state, captured `frame_000010` (24.3%), then moved to all-zero `view_1`, got action success + stable joint state, captured `frame_000011` (22.6%), and completed.

The latest attempt, after the timestamp-aligned collector work, again failed at the first movement to `view_2`:

```text
Checking current arm position against target: [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
Sending trajectory for target: [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
Trajectory goal accepted
Trajectory result timed out; requesting goal cancellation
Timed out waiting for trajectory execution result
```

It did not get as far as saving a new multiview capture. **The current arm position after that cancellation has not yet been rechecked.** Do not issue another trajectory until `/joint_states` is inspected.

### D. `collect_rgbd.py` timestamp-alignment correction

Original collector behavior:

- It synchronized RGB and depth images.
- It separately stored only `latest_joint_state`.
- When `/capture_rgbd` was called, it wrote whatever joint state was latest at service-callback time, not necessarily the one corresponding to the RGB-D timestamp.
- Older capture metadata showed offsets of 199 ms and 96 ms for `frame_000010` and `frame_000011`, respectively.

The collector was then edited to:

- Buffer timestamped joint-state messages (`deque`, max length 500).
- Use the midpoint of RGB and depth timestamps.
- Select the joint-state message closest to that image-pair timestamp.
- Reject capture if the closest message differs by more than 50 ms.
- Report `joint-state offset` in the service response.
- Preserve existing `captures.csv` schema and `/capture_rgbd` service.

A typo in the assistant-provided replacement import was corrected by the user. **The correct import is:**

```python
from cv_bridge import CvBridge
```

Do not change it to `from CvBridge import CvBridge`.

The source collector started successfully and logged:

```text
RGB-D collector ready: /home/vboxuser/CPMR3/ros2_ws/experiment_data/run_20261202_190820
Joint-state association tolerance: 50.0 ms
```

### E. Collector processes / node-name cleanup

The ROS executable is `collect_rgbd`; node name is `/rgbd_collector`.

Two old `ros2 run cpmr_ch12 collect_rgbd` process trees were found:

- Older: PIDs 85200 (ros2 run wrapper) and 85205 (collector child), started Dec 1 on `pts/156`.
- Newer: PIDs 127290 (wrapper) and 127291 (collector child), started Dec 2 on `pts/164`.

The old pair was stopped with:

```bash
kill -INT 85205 85200
```

Subsequent `ps` showed only newer pair 127290/127291. `ros2 node list | grep rgbd_collector` showed one `/rgbd_collector`, although a generic warning about duplicate node names in the broader ROS graph remained. Do not assume that warning alone means a second collector exists; inspect process list and filtered node list.

`pgrep -af '[c]ollect_rgbd.py'` returned no output because the collector was launched as the installed ROS executable, not a source-file command. Use:

```bash
ps -eo pid,ppid,lstart,tty,stat,args | grep '[c]ollect_rgbd'
```

for the verified installed executable process.

### F. Timestamp-aligned collector test and active run directory

The active collector parameters were queried:

```text
output_root = ~/CPMR3/ros2_ws/experiment_data
run_id = (empty)
```

Therefore, it creates a timestamped directory on startup. A previous check looked at the wrong path `run_20261202_190820`, which was empty apart from the CSV header. The actual active collector run was:

`~/CPMR3/ros2_ws/experiment_data/run_20261202_190920`

Manual service test:

```bash
ros2 service call /capture_rgbd std_srvs/srv/Trigger "{}"
```

Response:

```text
success=True
Saved frame_000001; valid depth: 69444/307200 pixels (22.6%); encoding: 32FC1; joint-state offset: 2.00 ms
```

The active run's `captures.csv` had 3 lines (header + two records): `frame_000000` and `frame_000001`. Both were `view_1`, and both joint positions were approximately all zero. Timestamp offsets were 0 ms and 2 ms. This verifies timestamp association for stationary captures, but **does not yet verify timestamp association while the arm is moving or at both different viewpoints**.

Both frames' RGB PNG and depth NPY files were verified to exist and load successfully:

- RGB shape `(480, 640, 3)`, dtype `uint8`.
- Depth shape `(480, 640)`, dtype `float32`.
- 69,444 / 307,200 valid depth pixels (22.6%).
- Valid depth range 0.925–4.763 m.

These two records are duplicate / same-pose `view_1` captures from manual service tests, not a validated two-view dataset.

---

## 7. Historical datasets and known measurements

### `run_20261130_175308`

This run contains 12 captures, RGB PNGs and depth NPYs. `frame_000010` was `view_2` with joint 1 at 0.2 rad; `frame_000011` was `view_1` with joint 1 near zero.

These image/depth arrays were readable:

| Capture | Valid depth | Fraction | Valid depth range |
|---|---:|---:|---:|
| frame_000010 | 74,795 / 307,200 | 24.35% | 0.857–4.763 m |
| frame_000011 | 69,444 / 307,200 | 22.61% | 0.925–4.763 m |

However, their joint-state timestamp offsets were 199 ms and 96 ms. They predate the 50 ms timestamp-association correction. Preserve them, but do not use their recorded pose metadata as precise camera pose ground truth without further recovery / qualification.

A previous 3x3 valid-depth grid for these frames showed substantial spatially structured invalid regions, not uniform missingness. The data was not sufficient on its own to prove the black box was correctly reconstructed.

### Previous first-order back-projection

Camera intrinsics used:

- `fx = fy = 554.25469`
- `cx = 320.5`, `cy = 240.5`

The previous script back-projected depth into the camera optical frame only. It produced broad scene-scale point sets with depth up to about 4.76 m. These were **camera-frame points, not world-frame reconstructions**. Camera-to-world transforms at each capture time are still needed before merging the two viewpoints.

---

## 8. Package and controller configuration

`src/cpmr_ch12/package.xml` was edited to include these runtime dependencies for the native action client:

- `action_msgs`
- `builtin_interfaces`
- `control_msgs`
- `trajectory_msgs`

`setup.py` includes this console entry point:

```python
'multiview_capture = cpmr_ch12.multiview_capture:main',
```

The `collect_rgbd` console entry is also present in the verified executable list.

`local_description/arms/gen3/6dof/ros2_controllers.yaml` defines `joint_trajectory_controller` with joints 1–6, position command interface, position/velocity state interfaces, and `allow_partial_joints_goal: false`.

The running controller parameter dump showed `open_loop_control: false`, `use_sim_time: true`, and a controller version `2.54.1`. The URDF identifies joints 1, 4, and 6 as continuous. The Python target-error check correctly uses shortest angular difference for these joints. Do not alter controller wraparound settings based solely on `gains.*.angle_wraparound: false`; those are PID-related values, while continuous-joint handling is also informed by the URDF.

---

## 9. Current unresolved problems / next work

### Priority 1 — Resolve the intermittent Python trajectory-result timeout

This is the immediate blocker to generating a new synchronized two-view run.

What is known:

- Direct CLI action execution succeeded and returned `Goal successfully reached!` / `STATUS_SUCCEEDED`.
- `multiview_capture` sometimes succeeds with both fixed targets, but it has repeatedly timed out waiting for its asynchronous result future, including one failure at 20 seconds and later a failure at 60 seconds.
- Increasing the timeout to 60 seconds permitted two successful multiview runs, but the most recent sequence again timed out at 60 seconds on the first move to `view_2`.
- The action goal was accepted; the missing item is the final result delivered to the Python client before timeout.
- `ReentrantCallbackGroup` was added but did not make the issue disappear.
- Keyboard teleop was found as another action client earlier and stopped; latest check then showed only the trajectory controller as action server and zero action clients when the capture process was not running.
- `/clock` was present and controller `use_sim_time` was `True`; `/clock` wall-time message rate around 80–98 Hz is not a measured RTF.

Next safe diagnostic after the failed run:

1. Check current arm state before sending another goal:

```bash
ros2 topic echo /joint_states --once
```

2. Check active action clients / server:

```bash
ros2 action info /joint_trajectory_controller/follow_joint_trajectory
```

3. Check current controller reference/actual state:

```bash
ros2 topic echo /joint_trajectory_controller/controller_state --once
```

4. Confirm only one collector process and node if relevant:

```bash
ps -eo pid,ppid,lstart,tty,stat,args | grep '[c]ollect_rgbd'
ros2 node list | grep rgbd_collector
```

Do not rerun the multiview sequence until current arm position and controller state are understood. Do not assume failure was caused by slow simulation, keyboard teleop, or callback-group contention; those were investigated but not proven as root cause. Consider instrumenting the native ActionClient result path (goal UUID, result-future `done()` state, executor/callback logs) or using a carefully controlled client test while the simulation runs. Avoid repeated broad rewrites.

### Priority 2 — Get one genuinely two-view capture run with the corrected collector

Once the action-result problem is reliable, run `multiview_capture` while exactly one `collect_rgbd` instance is running. It should yield:

- One record labelled `view_2`, joint 1 about 0.2 rad.
- One record labelled `view_1`, joint 1 about 0 rad.
- Both with timestamp offsets <=50 ms.
- Both RGB and depth files present and readable.

Check the actual latest run directory; do not assume the prior run ID. Use:

```bash
LATEST=$(ls -td ~/CPMR3/ros2_ws/experiment_data/run_* | head -n 1)
echo "$LATEST"
```

Then inspect CSV records and compute timestamp offsets. CSV keys include `capture_id`, `viewpoint_id`, `rgb_stamp_ns`, `depth_stamp_ns`, `joint_state_stamp_ns`, `joint_names`, and `joint_positions_rad`. The correct row key is `capture_id`, **not** `frame_id`.

### Priority 3 — Validate the actual view diversity and 3D data

- Compare RGB images and depth maps programmatically in the VM; the user does not find exporting screenshots convenient.
- Confirm the two joint configurations produce measurably different camera poses and useful differences in scene visibility.
- Use the correct robot/camera transform at the relevant image timestamp to convert optical-frame points to world coordinates.
- Verify point-cloud coordinates against known SDF box dimensions / positions.
- Separate the brown occluder and black validation box from background before drawing clearance conclusions.
- Existing depth coverage is around 22–24% for the recent scene captures. This alone is not a pass/fail result; inspect the spatial distribution and whether object surfaces have usable depth.

### Priority 4 — Complete spatial reasoning / evaluation / MobileNet component

After validated geometry:

- Validate obstacle / overhead-hazard geometry and clearance assessment.
- Determine whether the current scripts (`rgbd_clearance.py`, `rgbd_depth_segments.py`, `rgbd_cluster_inspection.py`, `obstacle_geometry.py`, `clearance_assessment.py`) run correctly on the newly validated multi-view data.
- Assess whether MobileNet viewpoint sufficiency prototype and data preparation / consolidation scripts are usable. Do not claim they're complete without actual tests.
- Keep the experiment evaluation within the professor-approved reduced scope. Potential measures previously discussed include hazard detection, clearance error, false-safe rate, view/time cost, and camera settling, but do not invent new rubric requirements.

### Priority 5 — Presentation, report, and video

Prepare the Dec 8 presentation, final report, and demonstration video from verified implementation/results. Make claims only when backed by logs, saved data, and measurements. User may use Claude solely as a proofreading / final-submission quality reviewer, not as an independent implementation authority.

---

## 10. Exact current data / command references

### Current known run directories

- `experiment_data/run_20261202_190820`: early direct-run collector directory, confirmed to contain only the CSV header when inspected; not the active service destination.
- `experiment_data/run_20261202_190920`: active installed collector run; has two successful manual `/capture_rgbd` records, both `view_1`, all-zero joints, 0–2 ms timestamp offset, RGB/depth files readable. **Not a genuine two-view run.**
- `experiment_data/run_20261130_175308`: 12 historical captures; frames 10/11 correspond to view2/view1 but pose timestamps were 199/96 ms offset.

The collector uses `output_root = ~/CPMR3/ros2_ws/experiment_data` and empty `run_id` unless configured otherwise; it creates a timestamped directory automatically on startup.

### Useful verified commands

Check executables:

```bash
ros2 pkg executables cpmr_ch12
```

Run the collector:

```bash
ros2 run cpmr_ch12 collect_rgbd
```

Run automated multiview sequence:

```bash
ros2 run cpmr_ch12 multiview_capture
```

Check controller:

```bash
ros2 control list_controllers
ros2 action info /joint_trajectory_controller/follow_joint_trajectory
```

Check collector:

```bash
ros2 node list | grep rgbd_collector
ros2 param get /rgbd_collector viewpoint_id
ros2 service list -t | grep capture_rgbd
```

Manual one-frame capture:

```bash
ros2 service call /capture_rgbd std_srvs/srv/Trigger "{}"
```

Inspect newest experiment:

```bash
LATEST=$(ls -td ~/CPMR3/ros2_ws/experiment_data/run_* | head -n 1)
echo "$LATEST"
head -n 1 "$LATEST/captures.csv"
tail -n 3 "$LATEST/captures.csv"
```

ROS 2 Humble does **not** support `ros2 service info`; valid observed service CLI verbs are `call`, `find`, `list`, `type`.

---

## 11. Working rules for the next assistant

The user has repeatedly lost time because the assistant guessed names, re-opened settled design decisions, asked for redundant output, or made unverified claims. Follow these rules:

1. **Treat this handoff and the actual workspace as the source of truth.** Inspect code/config before proposing changes.
2. Give the purpose of a task, then concise, complete commands for Ubuntu 22.04 / ROS 2 Humble.
3. Use exact verified names. `collect_rgbd` is the executable; `/rgbd_collector` is the node name. Check `ros2 pkg executables cpmr_ch12` instead of guessing.
4. User prefers one focused task at a time and complete terminal commands, expected results, and clear stop conditions.
5. Do not ask the user to export screenshots if an automated numerical or in-VM inspection will answer the question.
6. Do not rebuild the package for changes to source files run directly with `python3`, but rebuild when testing installed executables / package metadata.
7. When editing `collect_rgbd.py`, preserve `from cv_bridge import CvBridge` exactly.
8. Do not use unverified field names: CSV uses `capture_id`, not `frame_id`.
9. Do not assume latest run directory. The collector autogenerates timestamped directories when `run_id` is empty.
10. Do not declare a trajectory failure root cause based only on goal acceptance or a timeout. The controller action result and joint-state feedback are separate evidence; inspect both.
11. Do not change predefined viewpoint strategy, add MoveIt / IK, or redesign the project scope. Those decisions are settled.
12. Separate verified facts, hypotheses, and work remaining. Never present an inference as a confirmed project requirement or successful test.
13. Keep final-submission writing undergraduate engineering level, precise and evidence-based; no invented results or claims.

---

## 12. Immediate handoff starting point

At the moment this handoff was prepared:

- The corrected timestamp-aligned `collect_rgbd.py` had built / run successfully; the import is `from cv_bridge import CvBridge`.
- One active collector remained after cleanup (installed process pair 127290/127291 at the time of the last process listing); one `/rgbd_collector` appeared in the filtered ROS node list, although ROS emitted a generic duplicate-name warning for the wider graph.
- Manual capture to the active `run_20261202_190920` was verified: files present and readable; capture timestamps aligned within 0–2 ms.
- The latest attempt to run `multiview_capture` reached goal acceptance for `view_2` but timed out waiting 60 seconds for the action result and requested cancellation.
- The arm's post-cancellation joint state has **not** yet been checked. The next chat should begin by asking the user to run `ros2 topic echo /joint_states --once`, then inspect controller state / action info if needed. Do not send another movement command before confirming the current configuration.
- The immediate goal is to diagnose the intermittent action-result timeout and then produce a new two-view dataset using the timestamp-aligned collector. The existing manual stationary captures do not satisfy that two-view goal.
