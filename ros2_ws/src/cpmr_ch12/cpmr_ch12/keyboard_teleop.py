#!/usr/bin/env python3
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from pynput import keyboard

NAMES = [f"joint_{i}" for i in range(1, 7)]
INITIAL_SPEED = 0.12
SPEED_STEP = 0.03
MIN_SPEED = 0.03
MAX_SPEED = 1.20

LIMITS = [
    (-6.283, 6.283),
    (-2.19, 2.19),
    (-2.52, 2.52),
    (-6.283, 6.283),
    (-2.04, 2.04),
    (-6.283, 6.283),
]

KEYS = {
    "1": (0, 1), "q": (0, -1),
    "2": (1, 1), "w": (1, -1),
    "3": (2, 1), "e": (2, -1),
    "4": (3, 1), "r": (3, -1),
    "5": (4, 1), "t": (4, -1),
    "6": (5, 1), "y": (5, -1),
}


class Teleop(Node):
    def __init__(self):
        super().__init__("keyboard_teleop")
        self.publisher = self.create_publisher(
            Float64MultiArray,
            "/joint_velocity_controller/commands",
            10,
        )
        self.positions = {}
        self.pressed = set()
        self.speed = INITIAL_SPEED
        self.lock = threading.Lock()
        self.last_state_time = time.monotonic()

        self.create_subscription(
            JointState, "/joint_states", self.joint_cb, 10
        )
        self.timer = self.create_timer(
            0.02,
            self.publish_velocity,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )

    def joint_cb(self, msg):
        with self.lock:
            for name, position in zip(msg.name, msg.position):
                if name in NAMES:
                    self.positions[name] = position
            self.last_state_time = time.monotonic()

    def key_down(self, key):
        if key == keyboard.Key.esc:
            stop_event.set()
            return False
        try:
            char = key.char.lower()
        except (AttributeError, TypeError):
            return

        if char in ("+", "="):
            with self.lock:
                self.speed = min(MAX_SPEED, self.speed + SPEED_STEP)
                print(f"\nSpeed: {self.speed:.2f} rad/s")
            return

        if char in ("-", "_"):
            with self.lock:
                self.speed = max(MIN_SPEED, self.speed - SPEED_STEP)
                print(f"\nSpeed: {self.speed:.2f} rad/s")
            return

        if char in KEYS:
            with self.lock:
                self.pressed.add(char)

    def key_up(self, key):
        try:
            char = key.char.lower()
        except (AttributeError, TypeError):
            return
        if char in KEYS:
            with self.lock:
                self.pressed.discard(char)

    def publish_zero(self):
        msg = Float64MultiArray()
        msg.data = [0.0] * 6
        self.publisher.publish(msg)

    def publish_velocity(self):
        with self.lock:
            if (len(self.positions) != 6 or
                    time.monotonic() - self.last_state_time > 0.5):
                velocities = [0.0] * 6
            else:
                velocities = [0.0] * 6
                for char in self.pressed:
                    index, direction = KEYS[char]
                    position = self.positions.get(NAMES[index])
                    if position is None:
                        continue
                    low, high = LIMITS[index]
                    if (direction > 0 and position < high) or (
                            direction < 0 and position > low):
                        velocities[index] = direction * self.speed

        msg = Float64MultiArray()
        msg.data = velocities
        self.publisher.publish(msg)


stop_event = threading.Event()


def main():
    rclpy.init()
    node = Teleop()
    listener = keyboard.Listener(
        on_press=node.key_down,
        on_release=node.key_up,
    )

    try:
        print("\nKinova Gen3 continuous joint teleoperation")
        print("Hold 1/q, 2/w, 3/e, 4/r, 5/t, or 6/y to move.")
        print("Release the key to stop that joint. Esc exits.")
        print("+: increase speed | -: decrease speed")
        print(f"Initial speed: {node.speed:.2f} rad/s (range {MIN_SPEED:.2f}–{MAX_SPEED:.2f})\n")

        deadline = time.monotonic() + 10.0
        while rclpy.ok() and len(node.positions) != 6:
            if time.monotonic() > deadline:
                raise RuntimeError("Did not receive all six joint states.")
            rclpy.spin_once(node, timeout_sec=0.1)

        listener.start()
        while rclpy.ok() and not stop_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.02)

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print("Teleoperation stopped:", exc)
    finally:
        stop_event.set()
        with node.lock:
            node.pressed.clear()

        for _ in range(5):
            node.publish_zero()
            time.sleep(0.02)

        if listener.is_alive():
            listener.stop()
            #listener.join(0.5)

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
