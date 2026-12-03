
import csv
import json
import os
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import message_filters
import numpy as np
import rclpy

from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_srvs.srv import Trigger


class RGBDCollector(Node):

    def __init__(self):
        super().__init__('rgbd_collector')

        self.declare_parameter(
            'rgb_topic', '/wrist_mounted_camera/image')
        self.declare_parameter(
            'depth_topic', '/wrist_mounted_camera/depth_image')
        self.declare_parameter(
            'output_root', '~/CPMR3/ros2_ws/experiment_data')
        self.declare_parameter('run_id', '')
        self.declare_parameter('scene_id', 'scene_001')
        self.declare_parameter('viewpoint_id', 'view_1')
        self.declare_parameter('object_id', '')
        self.declare_parameter('visibility_label', '')
        self.declare_parameter('sync_slop_sec', 0.05)
        self.declare_parameter('joint_state_sync_slop_sec', 0.05)

        self.bridge = CvBridge()
        self.capture_count = 0

        self.latest_pair = None
        self.joint_state_buffer = deque(maxlen=500)

        self.joint_state_sync_slop_ns = int(
            self.get_parameter('joint_state_sync_slop_sec').value
            * 1_000_000_000
        )

        run_id = self.get_parameter('run_id').value
        if not run_id:
            run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S')

        output_root = os.path.expanduser(
            self.get_parameter('output_root').value)

        self.run_dir = Path(output_root) / run_id
        self.rgb_dir = self.run_dir / 'rgb'
        self.depth_dir = self.run_dir / 'depth'

        self.rgb_dir.mkdir(parents=True, exist_ok=False)
        self.depth_dir.mkdir(parents=True, exist_ok=False)

        self.csv_path = self.run_dir / 'captures.csv'
        self.csv_file = open(self.csv_path, 'w', newline='')
        self.csv_writer = csv.DictWriter(
            self.csv_file,
            fieldnames=[
                'capture_id',
                'rgb_stamp_ns',
                'depth_stamp_ns',
                'scene_id',
                'viewpoint_id',
                'object_id',
                'visibility_label',
                'rgb_path',
                'depth_path',
                'rgb_encoding',
                'depth_encoding',
                'width',
                'height',
                'valid_depth_pixels',
                'valid_depth_fraction',
                'depth_min_raw',
                'depth_max_raw',
                'joint_state_stamp_ns',
                'joint_names',
                'joint_positions_rad',
            ],
        )
        self.csv_writer.writeheader()
        self.csv_file.flush()

        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 10)

        rgb_sub = message_filters.Subscriber(
            self, Image, self.get_parameter('rgb_topic').value)
        depth_sub = message_filters.Subscriber(
            self, Image, self.get_parameter('depth_topic').value)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub],
            queue_size=10,
            slop=self.get_parameter('sync_slop_sec').value,
        )
        self.sync.registerCallback(self.image_callback)

        self.capture_service = self.create_service(
            Trigger, '/capture_rgbd', self.capture_callback)

        self.get_logger().info(f'RGB-D collector ready: {self.run_dir}')
        self.get_logger().info(
            'Call /capture_rgbd to save the latest synchronized image pair.')
        self.get_logger().info(
            'Joint-state association tolerance: '
            f'{self.joint_state_sync_slop_ns / 1_000_000:.1f} ms')

    @staticmethod
    def stamp_to_ns(stamp):
        return stamp.sec * 1_000_000_000 + stamp.nanosec

    def joint_state_callback(self, msg):
        stamp_ns = self.stamp_to_ns(msg.header.stamp)

        if stamp_ns <= 0:
            return

        self.joint_state_buffer.append((stamp_ns, msg))

    def image_callback(self, rgb_msg, depth_msg):
        self.latest_pair = (rgb_msg, depth_msg)

    def find_matching_joint_state(self, rgb_msg, depth_msg):
        rgb_stamp_ns = self.stamp_to_ns(rgb_msg.header.stamp)
        depth_stamp_ns = self.stamp_to_ns(depth_msg.header.stamp)

        if rgb_stamp_ns <= 0 or depth_stamp_ns <= 0:
            return None, None

        # Use the midpoint of the synchronized RGB-D timestamps.
        pair_stamp_ns = (rgb_stamp_ns + depth_stamp_ns) // 2

        if not self.joint_state_buffer:
            return None, None

        closest_stamp_ns, closest_msg = min(
            self.joint_state_buffer,
            key=lambda item: abs(item[0] - pair_stamp_ns)
        )

        difference_ns = abs(closest_stamp_ns - pair_stamp_ns)

        if difference_ns > self.joint_state_sync_slop_ns:
            return None, difference_ns

        return closest_msg, difference_ns

    def capture_callback(self, request, response):
        if self.latest_pair is None:
            response.success = False
            response.message = 'No synchronized RGB-D pair received yet.'
            return response

        rgb_msg, depth_msg = self.latest_pair

        joint_msg, joint_difference_ns = (
            self.find_matching_joint_state(rgb_msg, depth_msg)
        )

        if joint_msg is None:
            response.success = False

            if joint_difference_ns is None:
                response.message = (
                    'No valid timestamped joint-state message is available.'
                )
            else:
                response.message = (
                    'Capture rejected: closest joint-state timestamp differs '
                    f'from RGB-D timestamp by '
                    f'{joint_difference_ns / 1_000_000:.2f} ms; '
                    f'maximum allowed is '
                    f'{self.joint_state_sync_slop_ns / 1_000_000:.1f} ms.'
                )

            self.get_logger().warning(response.message)
            return response

        try:
            rgb = self.bridge.imgmsg_to_cv2(
                rgb_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(
                depth_msg, desired_encoding='passthrough')

            if rgb.shape[:2] != depth.shape[:2]:
                raise ValueError(
                    f'RGB and depth dimensions differ: '
                    f'{rgb.shape[:2]} vs {depth.shape[:2]}')

            if depth.ndim != 2:
                raise ValueError(
                    f'Expected a single-channel depth image, got {depth.shape}')

            valid = np.isfinite(depth) & (depth > 0)
            valid_count = int(np.count_nonzero(valid))
            valid_fraction = float(valid_count / depth.size)

            if valid_count:
                depth_min = float(np.min(depth[valid]))
                depth_max = float(np.max(depth[valid]))
            else:
                depth_min = ''
                depth_max = ''

            capture_id = f'frame_{self.capture_count:06d}'
            rgb_path = self.rgb_dir / f'{capture_id}.png'
            depth_path = self.depth_dir / f'{capture_id}.npy'

            if not cv2.imwrite(str(rgb_path), rgb):
                raise IOError(f'Could not write RGB image: {rgb_path}')

            np.save(depth_path, depth)

            joint_stamp_ns = self.stamp_to_ns(
                joint_msg.header.stamp)
            joint_names = json.dumps(list(joint_msg.name))
            joint_positions = json.dumps(list(joint_msg.position))

            self.csv_writer.writerow({
                'capture_id': capture_id,
                'rgb_stamp_ns': self.stamp_to_ns(rgb_msg.header.stamp),
                'depth_stamp_ns': self.stamp_to_ns(depth_msg.header.stamp),
                'scene_id': self.get_parameter('scene_id').value,
                'viewpoint_id': self.get_parameter('viewpoint_id').value,
                'object_id': self.get_parameter('object_id').value,
                'visibility_label': self.get_parameter(
                    'visibility_label').value,
                'rgb_path': str(rgb_path),
                'depth_path': str(depth_path),
                'rgb_encoding': rgb_msg.encoding,
                'depth_encoding': depth_msg.encoding,
                'width': depth_msg.width,
                'height': depth_msg.height,
                'valid_depth_pixels': valid_count,
                'valid_depth_fraction': valid_fraction,
                'depth_min_raw': depth_min,
                'depth_max_raw': depth_max,
                'joint_state_stamp_ns': joint_stamp_ns,
                'joint_names': joint_names,
                'joint_positions_rad': joint_positions,
            })
            self.csv_file.flush()

            self.capture_count += 1

            response.success = True
            response.message = (
                f'Saved {capture_id}; valid depth: '
                f'{valid_count}/{depth.size} pixels '
                f'({valid_fraction:.1%}); encoding: {depth_msg.encoding}; '
                f'joint-state offset: '
                f'{joint_difference_ns / 1_000_000:.2f} ms'
            )
            self.get_logger().info(response.message)

        except Exception as error:
            response.success = False
            response.message = str(error)
            self.get_logger().error(response.message)

        return response

    def destroy_node(self):
        self.csv_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RGBDCollector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

