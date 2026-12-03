import math
import time

import cv2
import numpy as np
import rclpy

from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


class ArucoDock(Node):
    """Look for an AprilTag target and drive to approximately 1 m from it."""

    def __init__(self):
        super().__init__("aruco_dock")

        self.target_distance = 1.00
        self.distance_tolerance = 0.05
        self.angle_tolerance = math.radians(3.0)

        self.max_linear_speed = 0.25
        self.max_reverse_speed = 0.12
        self.max_angular_speed = 0.50

        self.k_distance = 0.50
        self.k_angle = 1.50

        # Ignore an old detection after half a second.
        self.detection_timeout = 0.50

        self.cmd_pub = self.create_publisher(
            Twist,
            "/cmd_vel",
            10,
        )

        self.image_sub = self.create_subscription(
            Image,
            "/mycamera/image_raw",
            self.image_callback,
            10,
        )

        self.info_sub = self.create_subscription(
            CameraInfo,
            "/mycamera/camera_info",
            self.info_callback,
            10,
        )

        # Run the timer every 0.10 seconds.
        self.control_timer = self.create_timer(
            0.10,
            self.control_callback,
        )

        self.bridge = CvBridge()

        self.camera_matrix = None
        self.distortion = None

        self.aruco_dictionary = cv2.aruco.Dictionary_get(
            cv2.aruco.DICT_APRILTAG_36H10
        )
        self.aruco_parameters = cv2.aruco.DetectorParameters_create()
        self.target_width = 0.20

        self.target_visible = False
        self.target_x = 0.0
        self.target_z = 0.0
        self.target_id = -1
        self.last_detection_time = 0.0

        # The robot searches until it sees the target, then approaches it.
        self.state = "SEARCH"
        self.docked = False
        self.stable_dock_count = 0

        self.search_message_sent = False
        self.last_status_log_time = 0.0

        self.get_logger().info("Aruco docking controller started")

    def info_callback(self, msg):
        self.camera_matrix = np.asarray(
            msg.k,
            dtype=np.float64,
        ).reshape(3, 3)

        self.distortion = np.asarray(
            msg.d,
            dtype=np.float64,
        ).reshape(1, -1)

    def image_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8",
            )
        except CvBridgeError as error:
            self.get_logger().error(
                f"Could not convert image: {error}"
            )
            return

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = cv2.aruco.detectMarkers(
            gray,
            self.aruco_dictionary,
            parameters=self.aruco_parameters,
        )

        if ids is None:
            self.target_visible = False
            return

        if self.camera_matrix is None or self.distortion is None:
            self.target_visible = False
            return

        _, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners,
            self.target_width,
            self.camera_matrix,
            self.distortion,
        )

        candidates = []

        for marker_id, tvec in zip(ids.flatten(), tvecs):
            vector = np.asarray(tvec, dtype=np.float64).reshape(-1)

            if vector.size < 3:
                continue
            # x is the horizontal displacement, z is the forward distance.
            x = float(vector[0])
            z = float(vector[2])

            # Ignore anything that is behind the camera or at it.
            if z > 0.05:
                candidates.append((z, x, int(marker_id)))

        if not candidates:
            self.target_visible = False
            return

        # If more than one target is visible, use the closest one.
        z, x, marker_id = min(candidates, key=lambda item: item[0])

        self.target_visible = True
        self.target_x = x
        self.target_z = z
        self.target_id = marker_id
        self.last_detection_time = time.monotonic()

    def control_callback(self):
        # Once the robot has docked, the mission is finished.
        if self.docked:
            return

        target_is_recent = (
            self.target_visible
            and (
                time.monotonic() - self.last_detection_time
                <= self.detection_timeout
            )
        )

        if not target_is_recent:
            self.target_visible = False
            self.stable_dock_count = 0

            if self.state != "SEARCH":
                self.state = "SEARCH"
                self.get_logger().info("Target lost: searching")
                self.search_message_sent = False

            if not self.search_message_sent:
                self.get_logger().info("Target not visible: searching...")
                self.search_message_sent = True

            # No target, so rotate in place until one appears.
            self.publish_velocity(
                linear_x=0.0,
                angular_z=0.30,
            )
            return

        if self.state != "APPROACH":
            self.state = "APPROACH"
            self.get_logger().info("Target detected: approaching")

        self.search_message_sent = False

        angle_error = math.atan2(self.target_x, self.target_z)
        distance_error = self.target_z - self.target_distance

        current_time = time.monotonic()
        if current_time - self.last_status_log_time >= 0.50:
            self.get_logger().info(
                f"Target ID={self.target_id}  "
                f"x={self.target_x:.3f} m  "
                f"z={self.target_z:.3f} m  "
                f"angle={math.degrees(angle_error):.1f} deg"
            )
            self.last_status_log_time = current_time

        within_distance = abs(distance_error) <= self.distance_tolerance
        within_angle = abs(angle_error) <= self.angle_tolerance

        if within_distance and within_angle:
            self.stable_dock_count += 1
        else:
            self.stable_dock_count = 0

        # Require five or more readings before docking the robot.
        if self.stable_dock_count >= 5:
            self.docked = True
            self.state = "DOCKED"

            self.publish_velocity(0.0, 0.0)

            self.get_logger().info(
                "DOCKED: target centered and approximately 1.0 m away"
            )
            self.get_logger().info("Docking mission complete. Shutting down.")

            self.control_timer.cancel()

            if rclpy.ok():
                rclpy.shutdown()

            return

        angular_z = clamp(
            -self.k_angle * angle_error,
            -self.max_angular_speed,
            self.max_angular_speed,
        )

        linear_x = clamp(
            self.k_distance * distance_error,
            -self.max_reverse_speed,
            self.max_linear_speed,
        )

        # If the target is off to the side, turn before moving forward.
        if abs(angle_error) > math.radians(25.0):
            linear_x = 0.0
        elif abs(angle_error) > math.radians(10.0):
            linear_x *= 0.5

        self.publish_velocity(linear_x, angular_z)

    def publish_velocity(self, linear_x, angular_z):
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self.cmd_pub.publish(msg)

    def destroy_node(self):
        if rclpy.ok():
            self.publish_velocity(0.0, 0.0)

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDock()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publish_velocity(0.0, 0.0)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

