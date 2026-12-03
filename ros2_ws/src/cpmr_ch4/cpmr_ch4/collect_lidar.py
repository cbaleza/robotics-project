import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
import cv2


def euler_from_quaternion(quaternion):
    """
    Converts quaternion (w in last place) to euler roll, pitch, yaw.
    quaternion = [x, y, z, w]
    """

    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w

    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)

    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)

    pitch = np.arcsin(sinp)

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)

    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


class CollectLidar(Node):

    _WIDTH = 513
    _HEIGHT = 513
    _M_PER_PIXEL = 0.05

    def __init__(self):
        super().__init__('collect_lidar')

        self.get_logger().info(
            f'{self.get_name()} created'
        )

        # Map supplied by the Chapter 4 starter code.
        self._map = np.zeros(
            (
                CollectLidar._HEIGHT,
                CollectLidar._WIDTH
            ),
            dtype=np.uint8
        )

        # Robot pose.
        self._cur_x = 0.0
        self._cur_y = 0.0
        self._cur_t = 0.0

        self._have_odom = False

        self.create_subscription(
            Odometry,
            "/odom",
            self._odom_callback,
            1
        )

        self.create_subscription(
            LaserScan,
            "/scan",
            self._scan_callback,
            1
        )

    def _scan_callback(self, msg):

        if not self._have_odom:
            return

        angle = msg.angle_min

        for distance in msg.ranges:

            # Ignore invalid measurements.
            if math.isnan(distance):
                angle += msg.angle_increment
                continue

            if math.isinf(distance):
                angle += msg.angle_increment
                continue

            # Ignore values outside the valid sensor range.
            if distance < msg.range_min:
                angle += msg.angle_increment
                continue

            if distance > msg.range_max:
                angle += msg.angle_increment
                continue

            # Convert the measured LIDAR angle to world coordinates.
            world_angle = self._cur_t + angle

            # Convert the location of the returned LIDAR measurement to world coordinates.
            world_x = (
                self._cur_x
                + distance * math.cos(world_angle)
            )

            world_y = (
                self._cur_y
                + distance * math.sin(world_angle)
            )

            # Convert world coordinates into pixel coordinates.
            pixel_x = int(
                CollectLidar._WIDTH / 2
                + world_x / CollectLidar._M_PER_PIXEL
            )

            pixel_y = int(
                CollectLidar._HEIGHT / 2
                - world_y / CollectLidar._M_PER_PIXEL
            )

            # Only record points inside the map.
            if (
                0 <= pixel_x < CollectLidar._WIDTH
                and 0 <= pixel_y < CollectLidar._HEIGHT
            ):

                # A distance in a direction was returned from the LIDAR sensor, record point on map as occupied.
                self._map[pixel_y, pixel_x] = 255

            angle += msg.angle_increment

        cv2.imshow(
            'map',
            self._map
        )

        cv2.waitKey(10)

    def _odom_callback(self, msg):

        pose = msg.pose.pose

        self._cur_x = pose.position.x
        self._cur_y = pose.position.y

        _, _, self._cur_t = euler_from_quaternion(
            pose.orientation
        )

        self._have_odom = True

        self.get_logger().info(
            f"at ({self._cur_x},{self._cur_y},{self._cur_t})"
        )


def main(args=None):

    rclpy.init(args=args)

    node = CollectLidar()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

