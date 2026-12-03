# EECS 4421 Robotics Project — Status Record

Last updated: 2026-12-01
Status: Initial continuity record; requires ongoing verification.

## 1. Purpose

Develop an undergraduate robotics project using a simulated Kinova Gen3
6-DoF arm and RGB-D camera for obstacle and overhead-hazard detection,
spatial reasoning, and clearance assessment.

The project should remain within the agreed undergraduate scope.

## 2. Agreed project direction

- Simulation-first development.
- Kinova Gen3, 6 degrees of freedom.
- RGB-D camera.
- Pretrained MobileNet rather than the original ViT approach.
- Combine visual information with depth/geometric reasoning.
- Assess whether the observed scene is clear, blocked, or unresolved.
- Where the available observation is insufficient, consider whether an
  additional viewpoint is required.

Do not introduce additional project requirements without evidence.

## 3. Environment

- VM: HH-ROS2
- Operating system: Ubuntu 22.04
- ROS distribution: ROS 2 Humble
- Workspace: ~/CPMR3/ros2_ws
- Repository root: ~/CPMR3
- Robot: Kinova Gen3, 6 DoF
- Previously recorded Python version: 3.10.12
- Previously recorded kortex_api version: 2.6.0.post3
- Previously recorded Gazebo/Ignition version: 6.18.0

Versions should be rechecked when relevant.

## 4. Git repository

- Repository root: ~/CPMR3
- Remote: https://github.com/YorkCFR/CPMR3.git
- Branch: main
- Last observed commit: 957437e (Update README.md)
- Local changes and untracked files existed on 2026-12-01.
- No new commits were made during initial status-record setup.

Do not reset, clean, overwrite, or bulk-stage existing changes without
first inspecting them and obtaining the user's agreement.

## 5. Important project files

Previously identified files include:

- ros2_ws/kinova_camera_world_plugin.urdf.xacro
- ros2_ws/sim_worlds/
- ros2_ws/src/cpmr_ch12/launch/
- ros2_ws/src/cpmr_ch12/cpmr_ch12/
- ros2_ws/experiment_data/mobilenet_dataset_001/

These paths were previously reported but should be checked against the
current filesystem before relying on them.

## 6. Simulation and camera findings

Previously observed:

- Camera image topic: /wrist_mounted_camera/image
- Other reported topics: /depth_image and /points
- Camera information frame: color_optical_frame
- Camera image dimensions: 640 x 480
- Camera intrinsics previously reported:
  fx = 554.25469
  fy = 554.25469
  cx = 320.5
  cy = 240.5
- A runtime TF lookup between camera_color_frame and
  color_optical_frame previously succeeded after initially waiting.
- The camera_info topic previously returned a message.

Earlier observations included a low image publication rate and a low
point-cloud publication rate. These must be measured again before
treating them as current problems.

A previous controller-spawner issue involved waiting for
/controller_manager/list_controllers. Its current status is unknown.

## 7. Dataset annotation correction — important

Dataset directory previously identified:

ros2_ws/experiment_data/mobilenet_dataset_001/

For Scene 001:

- frame_000000: accepted, ADDITIONAL_VIEW_REQUIRED.
- frame_000001: excluded as an unlabelled duplicate pose.
- frame_000002: accepted, ADDITIONAL_VIEW_REQUIRED.

IMPORTANT: frame_000002 must NOT be labelled SUFFICIENT_VIEW or
discarded. The user explicitly corrected this annotation.

Previously identified metadata files requiring consistency checks:

- manifest.csv
- labels.csv
- dataset_audit.csv

The current contents must be inspected before editing.

The brown structure in the previously discussed camera image is the
occluder, not the target. The target is rgbd_validation_box.
Do not reverse these identities.

## 8. Previously identified simulation worlds

- sim_worlds/empty.sdf
- sim_worlds/kinova_occlusion.sdf
- sim_worlds/kinova_occlusion_scene_002.sdf
- sim_worlds/kinova_occlusion_scene_003.sdf
- sim_worlds/kinova_overhead_hazard.sdf
- sim_worlds/kinova_lateral_hazard_visual.sdf

Previously reported model names include:

- rgbd_validation_box
- rgbd_occluder

Their current contents and poses must be verified from the SDF files
before making further geometric claims.

## 9. Known uncertainties and outstanding verification

The following are NOT confirmed as resolved:

1. Current Gazebo launch and controller state.
2. Current camera image publication rate.
3. Current depth-image publication rate.
4. Current point-cloud publication rate.
5. Current TF availability and consistency during simulation.
6. Whether the current camera and point-cloud data support the intended
   geometric clearance assessment.
7. Whether the dataset metadata files all contain the corrected
   Scene 001 frame_000002 annotation.
8. Whether the current launch configuration selects the intended world.

Do not report these as fixed without new evidence.

## 10. Working rules for future ChatGPT sessions

- Read this file before proposing project changes.
- Inspect relevant source files and runtime state before making claims.
- Distinguish verified facts from historical observations and hypotheses.
- Preserve the user's explicit corrections.
- Do not invent professor feedback or project requirements.
- Use Ubuntu 22.04 and ROS 2 Humble instructions only.
- Explain the purpose of each technical action before giving commands.
- Work incrementally and avoid unnecessary troubleshooting.
- Do not claim a task is complete without evidence.

## 11. Next action

Resume from the latest actual simulation and camera state.

First inspect the current ROS 2 topics, camera publication rates,
point-cloud publication rate, and relevant TF relationships.
Use fresh terminal output rather than assuming earlier results still hold.

## 12. Update history

2026-12-01:
- Created initial continuity record.
- Confirmed Git repository root is ~/CPMR3.
- Confirmed branch main and last observed commit 957437e.
- Existing working-tree changes were present; none were discarded.
- Historical project details were carried forward and explicitly marked
  for re-verification where appropriate.
