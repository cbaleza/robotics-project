
#!/usr/bin/env python3

import threading
import time

import message_filters
import rclpy
import math

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectoryPoint

from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
from rcl_interfaces.srv import SetParameters
from sensor_msgs.msg import Image, JointState
from std_srvs.srv import Trigger
from rclpy.callback_groups import ReentrantCallbackGroup

JOINT_NAMES = [
    "joint_1", "joint_2", "joint_3",
    "joint_4", "joint_5", "joint_6"
]

VIEWPOINTS = [
    ("view_2", [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("view_1", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
]

JOINT_TOLERANCE = 0.015
STABLE_DURATION = 1.0

def stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

class MultiViewCapture(Node):

    def __init__(self):
        super().__init__("multiview_capture")

        self.trajectory_callback_group = ReentrantCallbackGroup()

        self.trajectory_client = ActionClient(
            self,
            FollowJointTrajectory,
            "/joint_trajectory_controller/follow_joint_trajectory",
            callback_group=self.trajectory_callback_group
        )

        self.capture_client = self.create_client(
            Trigger, "/capture_rgbd"
        )

        self.parameter_client = self.create_client(
            SetParameters, "/rgbd_collector/set_parameters"
        )

        self.latest_pair_stamp = None
        self.latest_joint_positions = {}
        self.latest_joint_receipt = 0.0

        self.state_lock = threading.Lock()

        rgb_sub = message_filters.Subscriber(
            self, Image, "/wrist_mounted_camera/image"
        )
        depth_sub = message_filters.Subscriber(
            self, Image, "/wrist_mounted_camera/depth_image"
        )

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub],
            queue_size=10,
            slop=0.05
        )
        self.sync.registerCallback(self.image_callback)

        self.joint_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_callback,
            10
        )

        self._executor = MultiThreadedExecutor(num_threads=2)
        self._executor.add_node(self)

        self._spin_thread = threading.Thread(
            target=self._executor.spin,
            name="multiview_ros_executor",
            daemon=True
        )
        self._spin_thread.start()

    def image_callback(self, rgb_msg, depth_msg):
        pair_stamp = max(stamp_ns(rgb_msg), stamp_ns(depth_msg))

        with self.state_lock:
            self.latest_pair_stamp = pair_stamp

    def joint_callback(self, msg):
        positions = dict(zip(msg.name, msg.position))

        with self.state_lock:
            self.latest_joint_positions = positions
            self.latest_joint_receipt = time.monotonic()

    def get_latest_pair_stamp(self):
        with self.state_lock:
            return self.latest_pair_stamp

    def get_joint_state(self):
        with self.state_lock:
            return (
                dict(self.latest_joint_positions),
                self.latest_joint_receipt
            )

    def wait_future(self, future, description, timeout=60.0):
        completed = threading.Event()
        future.add_done_callback(lambda _: completed.set())

        if not completed.wait(timeout):
            raise TimeoutError(f"Timed out waiting for {description}")

        return future.result()

    def wait_for_initial_pair(self):
        self.get_logger().info(
            "Waiting for an initial synchronized RGB-D pair"
        )

        while rclpy.ok():
            if self.get_latest_pair_stamp() is not None:
                return

            time.sleep(0.05)

        raise RuntimeError("ROS shutdown while waiting for RGB-D pair")

    def wait_for_joint_feedback(self):
        self.get_logger().info("Waiting for joint-state feedback")

        while rclpy.ok():
            positions, receipt = self.get_joint_state()

            if (
                positions
                and receipt
                and time.monotonic() - receipt <= 2.0
                and all(name in positions for name in JOINT_NAMES)
            ):
                return

            time.sleep(0.1)

        raise RuntimeError("ROS shutdown while waiting for joint feedback")

    def joint_error(self, name, current, target):
        error = current - target

        if name in ("joint_1", "joint_4", "joint_6"):
            error = (error + math.pi) % (2.0 * math.pi) - math.pi

        return abs(error)

    def at_target(self, positions):
        current, receipt = self.get_joint_state()

        if not receipt or time.monotonic() - receipt > 2.0:
            return False

        return all(
            name in current
            and self.joint_error(name, current[name], target)
            <= JOINT_TOLERANCE
            for name, target in zip(JOINT_NAMES, positions)
        )

    def wait_for_target(self, positions, timeout=15.0):
        stable_since = None
        last_receipt = None
        last_log = 0.0
        deadline = time.monotonic() + timeout

        self.get_logger().info(
            f"Monitoring joint positions for up to {timeout:.1f} seconds"
        )

        while rclpy.ok() and time.monotonic() < deadline:
            current, receipt = self.get_joint_state()

            if not receipt or time.monotonic() - receipt > 2.0:
                stable_since = None
                time.sleep(0.05)
                continue

            reached = all(
                name in current
                and self.joint_error(name, current[name], target)
                <= JOINT_TOLERANCE
                for name, target in zip(JOINT_NAMES, positions)
            )

            if reached:
                if receipt != last_receipt:
                    last_receipt = receipt

                    if stable_since is None:
                        stable_since = time.monotonic()

                if (
                    stable_since is not None
                    and time.monotonic() - stable_since >= STABLE_DURATION
                ):
                    self.get_logger().info(
                        "Joint-state feedback confirms target reached "
                        "and stable"
                    )
                    return
            else:
                stable_since = None
                last_receipt = receipt

                if time.monotonic() - last_log >= 5.0:
                    actual = [
                        round(current.get(name, float("nan")), 5)
                        for name in JOINT_NAMES
                    ]
                    self.get_logger().info(
                        f"Arm moving; current joint positions: {actual}"
                    )
                    last_log = time.monotonic()

            time.sleep(0.05)

        if not rclpy.ok():
            raise RuntimeError("ROS shutdown while waiting for arm movement")

        raise TimeoutError(
            f"Arm did not reach target within {timeout:.1f} seconds"
        )

    def set_viewpoint(self, viewpoint_id):
        request = SetParameters.Request()

        parameter = Parameter()
        parameter.name = "viewpoint_id"
        parameter.value = ParameterValue(
            type=ParameterType.PARAMETER_STRING,
            string_value=viewpoint_id
        )

        request.parameters = [parameter]

        future = self.parameter_client.call_async(request)
        results = self.wait_future(
            future, f"setting viewpoint_id to {viewpoint_id}"
        )

        if not results.results or not results.results[0].successful:
            raise RuntimeError(
                f"Could not set viewpoint_id to {viewpoint_id}"
            )

    def move_to(self, positions):
        self.get_logger().info(
            f"Checking current arm position against target: {positions}"
        )

        if self.at_target(positions):
            self.get_logger().info(
                "Arm is already at target; no movement required"
            )
            return

        if not self.trajectory_client.wait_for_server(timeout_sec=10.0):
            raise TimeoutError(
                "Joint trajectory action server was not available"
            )

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES

        point = JointTrajectoryPoint()
        point.positions = positions
        point.time_from_start = Duration(sec=5, nanosec=0)

        goal.trajectory.points = [point]

        self.get_logger().info(
            f"Sending trajectory for target: {positions}"
        )

        send_future = self.trajectory_client.send_goal_async(goal)
        goal_handle = self.wait_future(
            send_future, "trajectory goal acceptance", timeout=10.0
        )

        if not goal_handle.accepted:
            raise RuntimeError("Trajectory goal was rejected")

        self.get_logger().info("Trajectory goal accepted")

        result_future = goal_handle.get_result_async()

        try:
            wrapped_result = self.wait_future(
                result_future, "trajectory execution result", timeout=60.0
            )
        except TimeoutError:
            self.get_logger().error(
                "Trajectory result timed out; requesting goal cancellation"
            )
            cancel_future = goal_handle.cancel_goal_async()
            try:
                self.wait_future(
                    cancel_future, "trajectory cancellation", timeout=5.0
                )
            except TimeoutError:
                self.get_logger().error(
                    "Timed out waiting for trajectory cancellation response"
                )
            raise

        if wrapped_result.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(
                "Trajectory did not succeed; "
                f"action status: {wrapped_result.status}; "
                f"controller result: {wrapped_result.result}"
            )

        self.get_logger().info(
            "Trajectory action reported successful execution"
        )

        self.wait_for_target(positions)

    def capture_after_fresh_pair(self, previous_stamp):
        self.get_logger().info(
            "Waiting for a new synchronized RGB-D pair"
        )

        while rclpy.ok():
            current_stamp = self.get_latest_pair_stamp()

            if (
                current_stamp is not None
                and current_stamp > previous_stamp
            ):
                break

            time.sleep(0.05)

        if not rclpy.ok():
            raise RuntimeError(
                "ROS shutdown while waiting for RGB-D pair"
            )

        time.sleep(1.0)

        future = self.capture_client.call_async(Trigger.Request())
        response = self.wait_future(
            future, "RGB-D capture response"
        )

        if not response.success:
            raise RuntimeError(f"Capture failed: {response.message}")

        self.get_logger().info(
            f"Capture successful: {response.message}"
        )

    def run_sequence(self):
        if not self.capture_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("/capture_rgbd service is unavailable")

        if not self.parameter_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(
                "Collector parameter services are unavailable"
            )

        self.wait_for_initial_pair()
        self.wait_for_joint_feedback()

        for viewpoint_id, positions in VIEWPOINTS:
            previous_stamp = self.get_latest_pair_stamp()

            self.set_viewpoint(viewpoint_id)
            self.move_to(positions)
            self.capture_after_fresh_pair(previous_stamp)

        self.get_logger().info(
            "Automated two-viewpoint capture sequence completed"
        )

    def stop_executor(self):
        self._executor.remove_node(self)
        self._executor.shutdown()
        self._spin_thread.join(timeout=2.0)

def main(args=None):
    rclpy.init(args=args)
    node = MultiViewCapture()

    try:
        node.run_sequence()
    except Exception as error:
        node.get_logger().error(str(error))
        raise SystemExit(1)
    finally:
        node.stop_executor()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
