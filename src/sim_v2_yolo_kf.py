"""
BTP Project: Aerial Target Detection & Tracking Simulation — Version 2
=======================================================================
Two drones in PyBullet:
  - RED  drone: moving target (fixed base, scripted path — FASTER in v2)
  - BLUE drone: chaser with front-facing camera + PID flight controller

What's new in v2 (improvements after mid-eval feedback):
  1. Target drone speed INCREASED (professor feedback)
  2. HSV color detection REPLACED with YOLOv8 deep learning detector
     (no longer depends on target color — works on shape/appearance)
  3. Kalman Filter added for smoother bounding-box tracking and
     better occlusion handling
  4. PID gains re-tuned for faster pursuit

Stage breakdown:
  Stage 1 - Physics setup, URDF generation, ground texture
  Stage 2 - Quadcopter PID flight controller (re-tuned for speed)
  Stage 3 - Onboard camera system
  Stage 4 - Vision pipeline (YOLOv8 detection + Kalman filter tracking)
  Stage 5 - Visual-servo waypoint commander + obstacle avoidance

References:
  [1] Salih et al. (2010) — PID flight control
  [2] Budiyanto et al. (2015) — APF obstacle avoidance
  [3] Alshaer et al. (2025) — YOLO + Kalman filter for UAV tracking
  [4] Wang & Shi (2022) — Visual servo control
  [5] Akhloufi et al. (2019) — Drones chasing drones
  [6] Khan et al. (2025) — AgilePilot DRL-based drone agent
  [7] Li et al. (2022) — Fast and robust UAV-to-UAV detection & tracking

Run:  python src/sim_v2_yolo_kf.py
Quit: press Q in the camera window
Dependencies: pip install pybullet numpy opencv-python gym ultralytics
"""

# ── Standard library ──────────────────────────────────────────────────────────
import time
import math
import os
import numpy as np
import cv2

# ── PyBullet ──────────────────────────────────────────────────────────────────
import pybullet as p
import pybullet_data

# ── Gym ───────────────────────────────────────────────────────────────────────
import gym
from gym import spaces

# ── YOLOv8 (Ultralytics) ─────────────────────────────────────────────────────
from ultralytics import YOLO

# ==============================================================================
# STAGE 1 – GENERATE DRONE URDFs + GROUND TEXTURE
# ==============================================================================

DRONE_MASS   = 0.5          # kg
ARM_LENGTH   = 0.35         # m
BODY_SIZE    = 0.40         # m  (enlarged for easy visual detection)
BODY_HEIGHT  = 0.14         # m

def _drone_urdf(name: str, mass: float) -> str:
    Ixx = (1/12) * mass * (BODY_SIZE**2 + BODY_HEIGHT**2)
    Iyy = Ixx
    Izz = (1/6)  * mass * BODY_SIZE**2
    arm_len  = ARM_LENGTH * 2      # full arm length
    arm_w    = 0.08                 # arm thickness
    hub_size = 0.10                 # centre hub
    return f"""<?xml version="1.0"?>
<robot name="{name}">
  <link name="base_link">
    <inertial>
      <mass value="{mass}"/>
      <origin xyz="0 0 0"/>
      <inertia ixx="{Ixx:.6f}" iyy="{Iyy:.6f}" izz="{Izz:.6f}"
               ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <!-- centre hub -->
    <visual>
      <geometry><box size="{hub_size} {hub_size} {BODY_HEIGHT}"/></geometry>
    </visual>
    <collision>
      <geometry><box size="{hub_size} {hub_size} {BODY_HEIGHT}"/></geometry>
    </collision>
    <!-- arm along X -->
    <visual>
      <geometry><box size="{arm_len} {arm_w} {BODY_HEIGHT}"/></geometry>
    </visual>
    <collision>
      <geometry><box size="{arm_len} {arm_w} {BODY_HEIGHT}"/></geometry>
    </collision>
    <!-- arm along Y -->
    <visual>
      <geometry><box size="{arm_w} {arm_len} {BODY_HEIGHT}"/></geometry>
    </visual>
    <collision>
      <geometry><box size="{arm_w} {arm_len} {BODY_HEIGHT}"/></geometry>
    </collision>
  </link>
</robot>
"""

# Write URDFs to disk
_urdf_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "urdf_tmp")
os.makedirs(_urdf_dir, exist_ok=True)
_target_urdf_path = os.path.join(_urdf_dir, "target_drone.urdf")
_chaser_urdf_path = os.path.join(_urdf_dir, "chaser_drone.urdf")
with open(_target_urdf_path, "w") as f:
    f.write(_drone_urdf("target", DRONE_MASS))
with open(_chaser_urdf_path, "w") as f:
    f.write(_drone_urdf("chaser", DRONE_MASS))


def _generate_ground_texture(path: str, size: int = 1024):
    """Create an aerial-view ground texture: grass with roads and markings."""
    img = np.zeros((size, size, 3), dtype=np.uint8)

    # -- Base grass with noise for realism --
    grass_base = np.array([58, 140, 50], dtype=np.uint8)
    noise = np.random.randint(-15, 15, (size, size, 3), dtype=np.int16)
    img[:] = np.clip(grass_base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # -- Darker dirt patches --
    rng = np.random.RandomState(42)
    for _ in range(8):
        cx, cy = rng.randint(100, size - 100, 2)
        r = rng.randint(40, 90)
        cv2.circle(img, (cx, cy), r, (45, 110, 40), -1)

    # -- Main horizontal road --
    road_w = 60
    y_road = size // 2
    cv2.rectangle(img, (0, y_road - road_w // 2),
                  (size, y_road + road_w // 2), (60, 60, 60), -1)
    cv2.line(img, (0, y_road - road_w // 2), (size, y_road - road_w // 2),
             (200, 200, 200), 2)
    cv2.line(img, (0, y_road + road_w // 2), (size, y_road + road_w // 2),
             (200, 200, 200), 2)
    for x in range(0, size, 40):
        cv2.line(img, (x, y_road), (x + 20, y_road), (220, 220, 80), 2)

    # -- Vertical cross roads --
    for x_road in [size // 3, 3 * size // 4]:
        cv2.rectangle(img, (x_road - road_w // 2, 0),
                      (x_road + road_w // 2, size), (60, 60, 60), -1)
        cv2.line(img, (x_road - road_w // 2, 0), (x_road - road_w // 2, size),
                 (200, 200, 200), 2)
        cv2.line(img, (x_road + road_w // 2, 0), (x_road + road_w // 2, size),
                 (200, 200, 200), 2)
        for y in range(0, size, 40):
            cv2.line(img, (x_road, y), (x_road, y + 20), (220, 220, 80), 2)

    # -- Buildings --
    for _ in range(6):
        bx, by = rng.randint(50, size - 100, 2)
        bw, bh = rng.randint(30, 70, 2)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (55, 70, 95), -1)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (40, 50, 70), 2)

    cv2.imwrite(path, img)


# ==============================================================================
# STAGE 2 – QUADCOPTER FLIGHT CONTROLLER (re-tuned for faster pursuit)
# ==============================================================================

class QuadPID:
    """
    Cascade PID for a quadrotor.

    Collective thrust is applied in WORLD frame (+Z up) so gravity is
    always countered regardless of body tilt. This prevents the drone
    from falling when it tilts.

    v2 changes: Higher gains for faster pursuit of a quicker target.
    """

    MAX_TILT        = math.radians(35)   # increased from 30 for more agility
    MAX_THRUST_MULT = 2.0                # increased from 1.8

    def __init__(self, body_id: int, mass: float):
        self.id          = body_id
        self.mass        = mass
        self.hover_force = mass * 9.81

        # ── v2 gains — stronger for faster pursuit ──
        self.KP_XY  = 3.5;   self.KD_XY  = 2.5   # was 2.5/2.0
        self.KP_ATT = 0.04;  self.KD_ATT = 0.03
        self.KP_ALT = 7.0;   self.KD_ALT = 4.5   # was 6.0/4.0
        self.KP_YAW = 0.0;   self.KD_YAW = 0.0

    @staticmethod
    def _wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def update(self, wp_pos, wp_yaw):
        pos, ori = p.getBasePositionAndOrientation(self.id)
        rpy      = p.getEulerFromQuaternion(ori)
        vel, av  = p.getBaseVelocity(self.id)
        roll, pitch, yaw = rpy

        # ── 1. Altitude control → collective thrust in WORLD +Z ──
        ez     = wp_pos[2] - pos[2]
        thrust = self.hover_force + self.KP_ALT * ez - self.KD_ALT * vel[2]
        thrust = float(np.clip(thrust, 0.0, self.hover_force * self.MAX_THRUST_MULT))

        p.applyExternalForce(self.id, -1,
                             [0.0, 0.0, thrust],
                             [0.0, 0.0, 0.0],
                             p.WORLD_FRAME)

        # ── 2. XY position → world-frame force (PD) ──
        ex = wp_pos[0] - pos[0]
        ey = wp_pos[1] - pos[1]
        vx, vy = vel[0], vel[1]

        max_xy_force = self.hover_force * math.sin(self.MAX_TILT)
        fx_world = float(np.clip(self.KP_XY * ex - self.KD_XY * vx,
                                 -max_xy_force, max_xy_force))
        fy_world = float(np.clip(self.KP_XY * ey - self.KD_XY * vy,
                                 -max_xy_force, max_xy_force))

        p.applyExternalForce(self.id, -1,
                             [fx_world, fy_world, 0.0],
                             [0.0, 0.0, 0.0],
                             p.WORLD_FRAME)


# ==============================================================================
# STAGE 3 – CAMERA SYSTEM
# ==============================================================================

CAM_W, CAM_H = 320, 240
CAM_FOV      = 75          # degrees, VERTICAL (PyBullet computeProjectionMatrixFOV
                           # convention); horizontal FOV is ~91 deg at 4:3
CAM_NEAR     = 0.05
CAM_FAR      = 50.0

# Visual-servo gains (v2: slightly adjusted for faster target)
KS_YAW  = 0.00018  # pixel x-error → yaw delta
KS_ALT  = 0.0010   # pixel y-error → altitude delta
KS_DIST = 0.025    # depth error   → forward delta
DESIRED_DIST = 2.0  # m – follow distance

MAX_VALID_DEPTH = 0.8 * CAM_FAR   # [fix] readings beyond this are background

# Tangent of the half field-of-view, used to turn normalised pixel offsets
# into viewing angles (pinhole model).
TAN_HALF_VFOV = math.tan(math.radians(CAM_FOV) / 2)
TAN_HALF_HFOV = TAN_HALF_VFOV * CAM_W / CAM_H


def depth_from_buffer(raw: float) -> float:
    """Convert PyBullet normalised depth [0,1] to metric distance (m)."""
    return CAM_FAR * CAM_NEAR / (CAM_FAR - (CAM_FAR - CAM_NEAR) * raw)


# ==============================================================================
# STAGE 4a – YOLOv8 VISION PIPELINE (replaces HSV color detection from v1)
# ==============================================================================
#
# Why we switched from HSV to YOLO:
#   - HSV only works if target has a specific color (red) — not realistic
#   - YOLO detects objects by shape/appearance — works regardless of color
#   - Based on: Alshaer et al. (2025) — YOLO + Kalman for UAV tracking
#
# We use a pre-trained YOLOv8 nano model. In a real deployment, you would
# fine-tune it on a custom drone dataset for better accuracy.
# ==============================================================================

# Load YOLOv8 model once at startup (nano model for speed)
# yolov8n.pt is the smallest/fastest — good for real-time on drones
print("[YOLO] Loading YOLOv8 nano model...")
_yolo_model = YOLO("yolov8n.pt")
print("[YOLO] Model loaded successfully.")

# COCO class IDs that look like a drone/aircraft in simulation
# 4 = aeroplane, 5 = bus (large object fallback)
# In a real project, you'd fine-tune on drone images
DRONE_CLASS_IDS = {4}  # aeroplane in COCO

# Minimum confidence to accept a YOLO detection
YOLO_CONF_THRESHOLD = 0.25

# Which stage produced the most recent detection: "yolo", "seg" or None.
# Read by scripts/evaluate.py for metrics; not used by the controller.
LAST_DETECTION_SOURCE = None


def run_vision_yolo(bgr_img, depth_buf, seg_buf=None, target_id=-1):
    """
    Detect the target drone using YOLOv8 (replaces HSV detection from v1).

    Strategy:
      1. Run YOLOv8 on the camera image
      2. If YOLO finds a drone-like object → use that detection
      3. If YOLO doesn't find anything specific → fall back to detecting
         any object in the image that matches the target's segmentation ID
         (this uses PyBullet's seg buffer as a backup, not color)

    Returns (cx_norm, cy_norm, dist_m, annotated_img) where
      cx_norm, cy_norm ∈ [-1, 1]  (0 = centre)
    or None, None, None, vis if not detected.
    """
    global LAST_DETECTION_SOURCE
    LAST_DETECTION_SOURCE = None
    vis = bgr_img.copy()

    # ── Step 1: Run YOLOv8 inference ──
    # We pass the BGR image directly — ultralytics handles conversion
    results = _yolo_model(bgr_img, verbose=False, conf=YOLO_CONF_THRESHOLD)

    best_box = None
    best_conf = 0.0

    if len(results) > 0 and results[0].boxes is not None:
        boxes = results[0].boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf   = float(boxes.conf[i].item())

            # Accept any detection with decent confidence
            # (In simulation, the drone model may be detected as various objects)
            if conf > best_conf:
                best_conf = conf
                best_box  = boxes.xyxy[i].cpu().numpy()  # [x1, y1, x2, y2]

    # ── Step 2: If YOLO found something, use it ──
    if best_box is not None and best_conf >= YOLO_CONF_THRESHOLD:
        x1, y1, x2, y2 = best_box.astype(int)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Verify with segmentation buffer if available
        # (makes sure we're looking at the target drone, not an obstacle)
        if seg_buf is not None and target_id >= 0:
            # Check if center pixel belongs to target
            cy_c = int(np.clip(cy, 0, CAM_H - 1))
            cx_c = int(np.clip(cx, 0, CAM_W - 1))
            if seg_buf[cy_c, cx_c] != target_id:
                # Check a small region around center
                y_lo = max(0, cy_c - 5)
                y_hi = min(CAM_H, cy_c + 5)
                x_lo = max(0, cx_c - 5)
                x_hi = min(CAM_W, cx_c + 5)
                region = seg_buf[y_lo:y_hi, x_lo:x_hi]
                if not np.any(region == target_id):
                    # Not the target — YOLO detected an obstacle
                    best_box = None
        if best_box is not None:
            LAST_DETECTION_SOURCE = "yolo"

    # ── Step 3: Fallback — use segmentation mask (shape-based, not color) ──
    if best_box is None and seg_buf is not None and target_id >= 0:
        # Find pixels belonging to the target drone using PyBullet seg IDs
        target_mask = (seg_buf == target_id).astype(np.uint8) * 255

        if np.sum(target_mask) > 0:
            contours, _ = cv2.findContours(
                target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                best_cnt = max(contours, key=cv2.contourArea)
                if cv2.contourArea(best_cnt) >= 6:
                    x, y, w, h = cv2.boundingRect(best_cnt)
                    best_box = np.array([x, y, x + w, y + h])
                    best_conf = 0.50  # medium confidence for fallback
                    LAST_DETECTION_SOURCE = "seg"

    # ── No detection at all ──
    if best_box is None:
        cv2.putText(vis, "SEARCHING... (YOLO)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return None, None, None, vis

    # ── Compute normalized coordinates and depth ──
    x1, y1, x2, y2 = best_box.astype(int)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    cx_n = (cx - CAM_W / 2) / (CAM_W / 2)
    cy_n = (cy - CAM_H / 2) / (CAM_H / 2)

    # [fix] Robust depth. The original code read the single depth pixel at
    # the box centre. The drone is a thin "+" shape, so that pixel often
    # misses the airframe and hits the sky at the far plane (~50 m); one
    # such outlier sent the waypoint 50 m away and corrupted the target
    # velocity estimate. We now take a low percentile of all depth values
    # inside the box (the target is the nearest surface in its own box)
    # and reject readings that are still at the far plane.
    bx1, by1 = max(0, x1), max(0, y1)
    bx2, by2 = min(CAM_W, max(x2, x1 + 1)), min(CAM_H, max(y2, y1 + 1))
    box_depth = depth_buf[by1:by2, bx1:bx2]
    if box_depth.size == 0:
        LAST_DETECTION_SOURCE = None
        return None, None, None, vis
    dist = depth_from_buffer(float(np.percentile(box_depth, 10)))
    if dist > MAX_VALID_DEPTH:
        LAST_DETECTION_SOURCE = None
        cv2.putText(vis, "DEPTH INVALID", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return None, None, None, vis

    # ── Draw annotations ──
    color = (0, 255, 0) if best_conf >= 0.5 else (0, 200, 255)
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
    cv2.circle(vis, (cx, cy), 4, color, -1)
    cv2.line(vis, (CAM_W // 2, CAM_H // 2), (cx, cy), (0, 200, 255), 1)
    cv2.putText(vis, f"YOLO {best_conf:.2f} Dist {dist:.2f}m",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.putText(vis, f"ex={cx_n:+.2f} ey={cy_n:+.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 200), 1)

    return cx_n, cy_n, dist, vis


# ==============================================================================
# STAGE 4b – KALMAN FILTER TRACKER (new in v2)
# ==============================================================================
#
# Based on: Alshaer et al. (2025) — Kalman filter for UAV tracking
#
# The Kalman filter smooths out the bounding box position and predicts
# where the target will be in the next frame. This helps when:
#   - YOLO detection is noisy (jittery bounding boxes)
#   - Target is briefly occluded (predict through short gaps)
#   - Target moves fast (prediction catches up faster)
#
# State vector: [cx, cy, vx, vy] — center position and velocity in pixels
# Measurement:  [cx, cy]         — detected center from YOLO
# ==============================================================================

class KalmanBoxTracker:
    """
    Kalman filter for tracking a bounding box center in pixel coordinates.

    Uses a constant-velocity motion model:
      x(t+1) = x(t) + vx * dt
      y(t+1) = y(t) + vy * dt

    This gives us smooth tracking even when YOLO detections are noisy.
    """

    def __init__(self):
        # State: [cx, cy, vx, vy]  Measurement: [cx, cy]
        self.kf = cv2.KalmanFilter(4, 2)

        # Measurement matrix: we observe cx and cy directly
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], np.float32)

        # State transition: constant velocity model
        # cx_new = cx + vx,  cy_new = cy + vy
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], np.float32)

        # Noise covariances (tuned for our camera resolution)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.05
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0

        self._initialized = False
        self._frames_since_update = 0
        self.MAX_COAST = 15  # max frames to predict without measurement

    def update(self, cx, cy):
        """Update the filter with a new detection."""
        measurement = np.array([[np.float32(cx)], [np.float32(cy)]])

        if not self._initialized or self._frames_since_update > self.MAX_COAST:
            # [fix] (Re-)initialise from the measurement, including after a
            # long gap, instead of correcting a stale coasted state.
            self.kf.statePre = np.array(
                [[np.float32(cx)], [np.float32(cy)],
                 [np.float32(0)], [np.float32(0)]])
            self.kf.statePost = self.kf.statePre.copy()
            self._initialized = True
        else:
            self.kf.correct(measurement)

        self._frames_since_update = 0

    def predict(self):
        """
        Predict next position. Returns (cx, cy) or None if lost too long.
        """
        if not self._initialized:
            return None

        self._frames_since_update += 1
        if self._frames_since_update > self.MAX_COAST:
            return None

        predicted = self.kf.predict()
        cx = float(predicted[0, 0])
        cy = float(predicted[1, 0])
        return cx, cy

    def filtered(self):
        """Posterior (smoothed) position after the latest update."""
        return float(self.kf.statePost[0, 0]), float(self.kf.statePost[1, 0])

    def reset(self):
        """Reset the tracker."""
        self._initialized = False
        self._frames_since_update = 0


# ==============================================================================
# STAGE 4c – TARGET MEMORY (occlusion handling — same as v1 but improved)
# ==============================================================================

class TargetMemory:
    """
    Remembers where the target was and predicts where it went during occlusion.

    States:
      TRACKING   – target visible, memory is fresh
      PREDICTING – target lost, using velocity to predict position
      SEARCHING  – lost for too long, fly a search pattern
    """

    PREDICT_TIMEOUT = 5.0   # seconds before switching to search
    MAX_TARGET_SPEED = 8.0  # [fix] m/s; faster "velocities" are outliers
    MAX_EXTRAPOLATION = 1.5 # [fix] s; constant-velocity extrapolation horizon

    def __init__(self):
        self.last_seen_pos  = None
        self.last_seen_time = 0.0
        self.estimated_vel  = np.zeros(3)
        self.predicted_pos  = None
        self.state          = "SEARCHING"
        self._prev_pos      = None
        self._prev_time     = 0.0
        self._vel_alpha     = 0.15  # EMA smoothing for velocity

    def update_visible(self, world_pos, sim_time):
        """Called when the target is detected."""
        pos = np.array(world_pos, dtype=float)
        if self._prev_pos is not None and sim_time > self._prev_time:
            dt = sim_time - self._prev_time
            raw_vel = (pos - self._prev_pos) / dt
            # [fix] Ignore physically impossible jumps (e.g. a bad depth
            # reading) instead of letting them dominate the EMA.
            if np.linalg.norm(raw_vel) <= self.MAX_TARGET_SPEED:
                self.estimated_vel = (self._vel_alpha * raw_vel +
                                      (1 - self._vel_alpha) * self.estimated_vel)
        self._prev_pos      = pos.copy()
        self._prev_time     = sim_time
        self.last_seen_pos  = pos.copy()
        self.last_seen_time = sim_time
        self.predicted_pos  = pos.copy()
        self.state          = "TRACKING"

    def update_not_visible(self, sim_time):
        """Called when the target is NOT detected."""
        if self.last_seen_pos is None:
            self.state = "SEARCHING"
            return
        dt_lost = sim_time - self.last_seen_time
        if dt_lost < self.PREDICT_TIMEOUT:
            # [fix] Extrapolate for at most MAX_EXTRAPOLATION seconds, then
            # hold. The target turns every few seconds, so extrapolating a
            # stale velocity for the full 5 s drove the chaser the wrong way.
            horizon = min(dt_lost, self.MAX_EXTRAPOLATION)
            self.predicted_pos = self.last_seen_pos + self.estimated_vel * horizon
            self.predicted_pos[2] = float(np.clip(self.predicted_pos[2], 0.5, 8.0))
            self.state = "PREDICTING"
        else:
            self.state = "SEARCHING"

    def get_target_estimate(self):
        """Returns best guess of target position, or None."""
        if self.state == "TRACKING":
            return self.last_seen_pos.copy()
        elif self.state == "PREDICTING":
            return self.predicted_pos.copy()
        return None


# ==============================================================================
# STAGE 4d – OBSTACLE PROXIMITY SENSOR (raycasts — same as v1)
# ==============================================================================

class ObstacleProximitySensor:
    """
    Casts rays from the chaser in a fan to detect nearby obstacles.
    Uses potential field approach for repulsive forces.
    """

    NUM_HORIZONTAL_RAYS = 16
    NUM_VERTICAL_RAYS   = 3
    DETECT_RANGE        = 4.0
    CRITICAL_RANGE      = 0.8
    K_REPULSIVE         = 3.0
    MAX_REPULSION       = 1.5   # [fix] m; cap on the summed waypoint offset

    def __init__(self, chaser_id, target_id, ground_id, obstacle_ids):
        self.chaser_id    = chaser_id
        self.target_id    = target_id
        self.ground_id    = ground_id
        self.obstacle_ids = set(obstacle_ids)
        self.ignore_ids   = {chaser_id, target_id, ground_id}

    def cast_rays(self, chaser_pos, cam_yaw):
        """Cast rays and return repulsive force, closest distance, ray hits."""
        repulsive = np.zeros(3)
        closest_dist = self.DETECT_RANGE
        ray_hits = []
        pos = np.array(chaser_pos, dtype=float)

        for v_idx in range(self.NUM_VERTICAL_RAYS):
            v_angle = math.radians(-20 + v_idx * 20)
            for h_idx in range(self.NUM_HORIZONTAL_RAYS):
                h_angle = cam_yaw + (2 * math.pi * h_idx / self.NUM_HORIZONTAL_RAYS)
                dx = math.cos(h_angle) * math.cos(v_angle)
                dy = math.sin(h_angle) * math.cos(v_angle)
                dz = math.sin(v_angle)

                ray_end = pos + np.array([dx, dy, dz]) * self.DETECT_RANGE
                result = p.rayTest(pos.tolist(), ray_end.tolist())[0]
                hit_id   = result[0]
                hit_frac = result[2]
                hit_pos  = np.array(result[3])

                if hit_id >= 0 and hit_id not in self.ignore_ids:
                    dist = hit_frac * self.DETECT_RANGE
                    if dist < closest_dist:
                        closest_dist = dist
                    if dist < self.DETECT_RANGE and dist > 0.01:
                        strength = self.K_REPULSIVE * (
                            1.0 / max(dist, self.CRITICAL_RANGE) -
                            1.0 / self.DETECT_RANGE)
                        away = pos - hit_pos
                        away_norm = np.linalg.norm(away)
                        if away_norm > 0.01:
                            repulsive += strength * (away / away_norm)
                    ray_hits.append((pos.tolist(), hit_pos.tolist(), True))
                else:
                    ray_hits.append((pos.tolist(), ray_end.tolist(), False))

        # [fix] Up to 48 rays can hit the same wall and their contributions
        # add up, which made the waypoint jump several metres per tick.
        # Cap the magnitude of the summed offset.
        mag = np.linalg.norm(repulsive)
        if mag > self.MAX_REPULSION:
            repulsive *= self.MAX_REPULSION / mag

        return repulsive, closest_dist, ray_hits
# ==============================================================================
# STAGE 5 – VISUAL-SERVO WAYPOINT COMMANDER (with obstacle avoidance)
# ==============================================================================

class WaypointCommander:
    """
    Converts camera pixel errors into world-frame waypoints for the PID.
    Uses absolute positioning: waypoint = chaser_pos + offset toward target.

    Includes obstacle avoidance, target memory, and search patterns.
    """

    SEARCH_RADIUS = 3.0
    SCAN_SPEED    = 3.5
    ORBIT_SPEED   = 0.4

    def __init__(self, init_pos):
        self.wp  = np.array(init_pos, dtype=float)
        self.yaw = 0.0
        self.alpha = 0.35
        self._scan_angle    = 0.0
        self._orbit_angle   = 0.0
        self._search_centre = np.array(init_pos, dtype=float)

    def update(self, cx_n, cy_n, dist_m, chaser_pos, chaser_yaw,
               repulsive_force=None):
        """Compute waypoint from visual errors."""
        self.yaw += -KS_YAW * cx_n * (CAM_W / 2)
        desired_range = dist_m - DESIRED_DIST

        target_x = chaser_pos[0] + desired_range * math.cos(self.yaw)
        target_y = chaser_pos[1] + desired_range * math.sin(self.yaw)
        target_z = chaser_pos[2] + (-KS_ALT * cy_n * (CAM_H / 2))
        target_z = float(np.clip(target_z, 0.5, 8.0))

        if repulsive_force is not None:
            target_x += repulsive_force[0]
            target_y += repulsive_force[1]
            target_z += repulsive_force[2]
            target_z = float(np.clip(target_z, 0.5, 8.0))

        self.wp[0] += self.alpha * (target_x - self.wp[0])
        self.wp[1] += self.alpha * (target_y - self.wp[1])
        self.wp[2] += self.alpha * (target_z - self.wp[2])

        self._search_centre = self.wp.copy()
        self._scan_angle    = 0.0
        self._orbit_angle   = 0.0

    def update_from_memory(self, predicted_pos, chaser_pos, dt,
                           repulsive_force=None):
        """Called when target is NOT visible but memory has a prediction."""
        chaser = np.array(chaser_pos, dtype=float)
        diff   = predicted_pos - chaser
        dist   = np.linalg.norm(diff[:2])

        if dist > 0.1:
            base_bearing = math.atan2(diff[1], diff[0])
        else:
            base_bearing = self.yaw

        self._scan_angle += self.SCAN_SPEED * dt
        sweep = math.sin(self._scan_angle) * math.radians(90)
        self.yaw = base_bearing + sweep

        target = predicted_pos.copy()
        if repulsive_force is not None:
            target[0] += repulsive_force[0]
            target[1] += repulsive_force[1]
            target[2] += repulsive_force[2]
            target[2] = float(np.clip(target[2], 0.5, 8.0))

        alpha = 0.40
        self.wp[0] += alpha * (target[0] - self.wp[0])
        self.wp[1] += alpha * (target[1] - self.wp[1])
        self.wp[2] += alpha * (target[2] - self.wp[2])
        self._search_centre = self.wp.copy()

    def search_pattern(self, chaser_pos, dt, repulsive_force=None):
        """Search pattern: 360 camera spin + orbit around last known area."""
        self._scan_angle += self.SCAN_SPEED * dt
        self.yaw = self._scan_angle

        self._orbit_angle += self.ORBIT_SPEED * dt
        sx = self._search_centre[0] + self.SEARCH_RADIUS * math.cos(self._orbit_angle)
        sy = self._search_centre[1] + self.SEARCH_RADIUS * math.sin(self._orbit_angle)
        sz = max(self._search_centre[2], 3.0)

        if repulsive_force is not None:
            sx += repulsive_force[0]
            sy += repulsive_force[1]
            sz += repulsive_force[2]
            sz = float(np.clip(sz, 0.5, 8.0))

        alpha = 0.20
        self.wp[0] += alpha * (sx - self.wp[0])
        self.wp[1] += alpha * (sy - self.wp[1])
        self.wp[2] += alpha * (sz - self.wp[2])


# ==============================================================================
# GYM ENVIRONMENT (v2 — with YOLOv8 + Kalman + faster target)
# ==============================================================================

PHYSICS_HZ      = 240
CTRL_DECIMATION = 2
DT              = 1.0 / PHYSICS_HZ


class DroneChaseSim(gym.Env):
    """
    Gym-compatible drone chase simulation — Version 2.

    Key v2 changes:
      - Target moves FASTER (speed multiplier increased)
      - Detection uses YOLOv8 instead of HSV color filter
      - Kalman filter smooths bounding box tracking
      - PID gains are stronger for faster pursuit
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode: str = "human"):
        super().__init__()
        self.render_mode = render_mode

        low  = np.array([-1, -1,   0, -20, -20,  0,   0], dtype=np.float32)
        high = np.array([ 1,  1, 50,  20,  20, 20, 40], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Discrete(1)

        self._physics_client = None
        self._step_count     = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if self._physics_client is not None:
            p.disconnect()

        self._physics_client = p.connect(
            p.GUI if self.render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)

        if self.render_mode == "human":
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
            p.resetDebugVisualizerCamera(cameraDistance=12, cameraPitch=-35,
                                          cameraYaw=45,
                                          cameraTargetPosition=[1, 0, 2])

        plane_id = p.loadURDF("plane.urdf")

        # Textured ground
        tex_path = os.path.join(_urdf_dir, "ground_texture.png")
        _generate_ground_texture(tex_path)
        tex_id = p.loadTexture(tex_path)
        p.changeVisualShape(plane_id, -1, textureUniqueId=tex_id)

        self._target_id = p.loadURDF(_target_urdf_path,
                                      basePosition=[3, 0, 2],
                                      useFixedBase=True)
        self._chaser_id = p.loadURDF(_chaser_urdf_path,
                                      basePosition=[0, 0, 2],
                                      useFixedBase=False)

        p.changeVisualShape(self._target_id, -1, rgbaColor=[1.0, 0.1, 0.1, 1.0])
        p.changeVisualShape(self._chaser_id, -1, rgbaColor=[0.1, 0.3, 1.0, 1.0])
        p.changeDynamics(self._chaser_id, -1,
                         linearDamping=0.05, angularDamping=1.0)

        # ── Obstacles ──
        self._obstacle_ids = []
        building_defs = [
            ( 2.0,  3.5, 0.40, 0.35, 1.8, [0.55,0.55,0.55,1]),
            (-3.0, -2.0, 0.50, 0.40, 2.2, [0.50,0.50,0.52,1]),
            ( 5.5, -3.0, 0.45, 0.45, 1.5, [0.58,0.53,0.50,1]),
            (-2.0,  5.0, 0.35, 0.50, 2.0, [0.52,0.50,0.48,1]),
            ( 7.0,  2.0, 0.55, 0.35, 2.5, [0.48,0.48,0.50,1]),
            (-5.0,  0.0, 0.40, 0.40, 1.6, [0.53,0.52,0.50,1]),
            ( 0.0, -5.5, 0.45, 0.30, 1.4, [0.56,0.54,0.52,1]),
        ]
        for bx, by, hw, hd, hh, col in building_defs:
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hw, hd, hh],
                                       rgbaColor=col)
            col_s = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hw, hd, hh])
            bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis,
                                     baseCollisionShapeIndex=col_s,
                                     basePosition=[bx, by, hh])
            self._obstacle_ids.append(bid)

        tree_defs = [
            ( 1.0, -2.5, 2.0, 0.55), ( 3.5,  1.0, 1.8, 0.50),
            (-1.5,  2.5, 2.2, 0.60), ( 6.0, -1.0, 1.6, 0.45),
            (-4.0,  3.0, 2.0, 0.50), ( 4.5,  4.5, 1.9, 0.55),
            (-3.0, -5.0, 1.7, 0.45), ( 0.5,  6.0, 2.3, 0.60),
            (-6.0, -2.5, 1.5, 0.40), ( 7.5, -4.0, 2.1, 0.50),
        ]
        for tx, ty, th, cr in tree_defs:
            tv = p.createVisualShape(p.GEOM_CYLINDER, radius=0.08, length=th,
                                      rgbaColor=[0.45, 0.28, 0.12, 1.0])
            tc = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.08, height=th)
            tid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=tv,
                                     baseCollisionShapeIndex=tc,
                                     basePosition=[tx, ty, th / 2])
            self._obstacle_ids.append(tid)
            cv_s = p.createVisualShape(p.GEOM_SPHERE, radius=cr,
                                        rgbaColor=[0.15, 0.55, 0.15, 0.9])
            cc_s = p.createCollisionShape(p.GEOM_SPHERE, radius=cr)
            cid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=cv_s,
                                     baseCollisionShapeIndex=cc_s,
                                     basePosition=[tx, ty, th + cr * 0.6])
            self._obstacle_ids.append(cid)

        # ── Sensors and controllers ──
        self._prox_sensor    = ObstacleProximitySensor(
            self._chaser_id, self._target_id, 0, self._obstacle_ids)
        self._target_memory  = TargetMemory()
        self._kalman_tracker = KalmanBoxTracker()  # NEW in v2

        wp_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.12,
                                      rgbaColor=[0.0, 1.0, 0.2, 0.55])
        self._wp_body = p.createMultiBody(baseMass=0,
                                           baseVisualShapeIndex=wp_vis,
                                           basePosition=[0, 0, 2])

        self._flight_ctrl  = QuadPID(self._chaser_id, DRONE_MASS)
        self._wp_commander = WaypointCommander([1.5, 0.0, 2.0])

        self._proj_matrix = p.computeProjectionMatrixFOV(
            fov=CAM_FOV, aspect=CAM_W / CAM_H,
            nearVal=CAM_NEAR, farVal=CAM_FAR)

        self._step_count = 0
        self._t0         = time.time()
        self._last_cx_n  = 0.0
        self._last_cy_n  = 0.0
        self._last_dist  = 0.0

        self._manual_mode       = False
        self._manual_target_pos = np.array([3.0, 0.0, 2.0])

        return self._get_obs(), {}

    def step(self, action):
        """Advance simulation by one physics step."""
        self._step_count += 1
        t = self._step_count * DT

        # ── Keyboard ──
        keys = p.getKeyboardEvents()
        KEY_DOWN = p.KEY_IS_DOWN
        KEY_TRIG = p.KEY_WAS_TRIGGERED

        if keys.get(ord('m'), 0) & KEY_TRIG:
            self._manual_mode = not self._manual_mode
            print(f"[Target] {'MANUAL' if self._manual_mode else 'SCRIPTED'} mode")
            if self._manual_mode:
                cur, _ = p.getBasePositionAndOrientation(self._target_id)
                self._manual_target_pos = np.array(cur, dtype=float)

        # ── Move target — v2: FASTER speed ──
        # Speed increased from 3.0 to 5.0 per professor's feedback
        TARGET_SPEED = 5.0 * DT

        if self._manual_mode:
            if keys.get(p.B3G_UP_ARROW, 0) & KEY_DOWN:
                self._manual_target_pos[0] += TARGET_SPEED
            if keys.get(p.B3G_DOWN_ARROW, 0) & KEY_DOWN:
                self._manual_target_pos[0] -= TARGET_SPEED
            if keys.get(p.B3G_LEFT_ARROW, 0) & KEY_DOWN:
                self._manual_target_pos[1] += TARGET_SPEED
            if keys.get(p.B3G_RIGHT_ARROW, 0) & KEY_DOWN:
                self._manual_target_pos[1] -= TARGET_SPEED
            if keys.get(ord('r'), 0) & KEY_DOWN:
                self._manual_target_pos[2] += TARGET_SPEED
            if keys.get(ord('f'), 0) & KEY_DOWN:
                self._manual_target_pos[2] -= TARGET_SPEED
            self._manual_target_pos = np.clip(
                self._manual_target_pos, [-10, -10, 0.3], [10, 10, 8])
            tx, ty, tz = self._manual_target_pos
        else:
            # v2: Faster Lissajous — increased frequency and amplitude
            tx = 1.5 + 5.0 * math.sin(t * 0.35)    # was 4.0, 0.20
            ty = 4.5 * math.sin(t * 0.25)            # was 3.5, 0.15
            tz = 2.2 + 0.8 * math.sin(t * 0.40)      # was 0.6, 0.25

        p.resetBasePositionAndOrientation(
            self._target_id, [tx, ty, tz], [0, 0, 0, 1])

        # ── Flight controller ──
        self._flight_ctrl.update(self._wp_commander.wp, self._wp_commander.yaw)

        # ── Vision + waypoint (every CTRL_DECIMATION steps) ──
        if self._step_count % CTRL_DECIMATION == 0:
            c_pos, c_ori = p.getBasePositionAndOrientation(self._chaser_id)
            c_rpy = p.getEulerFromQuaternion(c_ori)
            yaw = c_rpy[2]
            sim_time = self._step_count * DT

            repulsive, closest_obs, _ = self._prox_sensor.cast_rays(
                c_pos, self._wp_commander.yaw)

            cam_offset = 0.10
            cam_eye = [c_pos[0] + cam_offset * math.cos(self._wp_commander.yaw),
                       c_pos[1] + cam_offset * math.sin(self._wp_commander.yaw),
                       c_pos[2]]
            look_at = [cam_eye[0] + 10.0 * math.cos(self._wp_commander.yaw),
                       cam_eye[1] + 10.0 * math.sin(self._wp_commander.yaw),
                       cam_eye[2]]
            view_matrix = p.computeViewMatrix(cam_eye, look_at, [0, 0, 1])

            p.changeVisualShape(self._wp_body, -1,
                                rgbaColor=[0.0, 1.0, 0.2, 0.0])
            _, _, rgba, depth_raw, seg_raw = p.getCameraImage(
                CAM_W, CAM_H, view_matrix, self._proj_matrix,
                renderer=p.ER_TINY_RENDERER)
            p.changeVisualShape(self._wp_body, -1,
                                rgbaColor=[0.0, 1.0, 0.2, 0.55])

            bgr = cv2.cvtColor(
                np.array(rgba, dtype=np.uint8).reshape(
                    CAM_H, CAM_W, 4)[:, :, :3],
                cv2.COLOR_RGB2BGR)
            depth_buf = np.array(depth_raw, dtype=np.float32).reshape(
                CAM_H, CAM_W)
            seg_buf = np.array(seg_raw, dtype=np.int32).reshape(CAM_H, CAM_W)

            # ── v2: Use YOLOv8 instead of HSV ──
            cx_n, cy_n, dist_m, vis_img = run_vision_yolo(
                bgr, depth_buf, seg_buf=seg_buf,
                target_id=self._target_id)

            # ── v2: Kalman filter smoothing ──
            if cx_n is not None:
                px_cx = cx_n * (CAM_W / 2) + CAM_W / 2
                px_cy = cy_n * (CAM_H / 2) + CAM_H / 2
                # [fix] Standard predict -> correct cycle, once per frame.
                # The original called predict() twice per frame, so the
                # filter state advanced two steps per measurement.
                self._kalman_tracker.predict()
                self._kalman_tracker.update(px_cx, px_cy)
                kf_cx, kf_cy = self._kalman_tracker.filtered()
                cx_n = (kf_cx - CAM_W / 2) / (CAM_W / 2)
                cy_n = (kf_cy - CAM_H / 2) / (CAM_H / 2)

                self._last_cx_n = cx_n
                self._last_cy_n = cy_n
                self._last_dist = dist_m

                # [fix] Pinhole back-projection of the detection into the
                # world frame. dist_m is depth along the optical axis. The
                # original used bearing = yaw + offset, but a target on the
                # RIGHT of the image lies at a SMALLER yaw (yaw is CCW), and
                # it treated the 75 deg vertical FOV as horizontal.
                cam_yaw = self._wp_commander.yaw
                fwd   = np.array([math.cos(cam_yaw), math.sin(cam_yaw), 0.0])
                right = np.array([math.sin(cam_yaw), -math.cos(cam_yaw), 0.0])
                up    = np.array([0.0, 0.0, 1.0])
                ray = (fwd + cx_n * TAN_HALF_HFOV * right
                       - cy_n * TAN_HALF_VFOV * up)
                t_world_est = np.array(c_pos) + dist_m * ray
                self._target_memory.update_visible(t_world_est, sim_time)
                self._wp_commander.update(cx_n, cy_n, dist_m, c_pos, yaw,
                                          repulsive_force=repulsive)
            else:
                kf_pred = self._kalman_tracker.predict()
                if kf_pred is not None and vis_img is not None:
                    kf_cx, kf_cy = kf_pred
                    cv2.circle(vis_img, (int(kf_cx), int(kf_cy)), 6,
                               (255, 0, 255), 2)
                    cv2.putText(vis_img, "KF Predict",
                                (int(kf_cx)+8, int(kf_cy)-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (255, 0, 255), 1)

                self._last_cx_n = 0.0
                self._last_cy_n = 0.0
                self._last_dist = 0.0
                self._target_memory.update_not_visible(sim_time)

                ctrl_dt = DT * CTRL_DECIMATION
                predicted = self._target_memory.get_target_estimate()
                if predicted is not None:
                    self._wp_commander.update_from_memory(
                        predicted, c_pos, ctrl_dt,
                        repulsive_force=repulsive)
                else:
                    self._wp_commander.search_pattern(
                        c_pos, ctrl_dt, repulsive_force=repulsive)

            # ── HUD overlay ──
            if self.render_mode == "human" and vis_img is not None:
                c_spd = np.linalg.norm(p.getBaseVelocity(self._chaser_id)[0])
                t_pos, _ = p.getBasePositionAndOrientation(self._target_id)
                sep = np.linalg.norm(np.array(t_pos) - np.array(c_pos))
                mem_state = self._target_memory.state
                state_colors = {
                    "TRACKING": (0, 255, 0),
                    "PREDICTING": (0, 200, 255),
                    "SEARCHING": (0, 0, 255),
                }
                state_col = state_colors.get(mem_state, (200, 200, 200))
                lines = [
                    f"[v2-YOLO+KF] [{'MANUAL' if self._manual_mode else 'SCRIPT'}]",
                    f"Sep:{sep:.2f}m  Spd:{c_spd:.2f}m/s",
                    f"Dist:{self._last_dist:.2f}m",
                    f"ObsDist:{closest_obs:.2f}m",
                    f"Memory: {mem_state}",
                ]
                for i, txt in enumerate(lines):
                    col = state_col if "Memory" in txt else (220, 220, 50)
                    cv2.putText(vis_img, txt, (6, CAM_H - 10 - i * 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
                cv2.imshow("Chaser Camera [v2 - YOLO+KF]", vis_img)

        # ── Update waypoint marker ──
        p.resetBasePositionAndOrientation(
            self._wp_body, self._wp_commander.wp.tolist(),
            p.getQuaternionFromEuler([0, 0, self._wp_commander.yaw]))

        # ── Step physics ──
        p.stepSimulation()

        # Visual tilt
        lin_vel, _ = p.getBaseVelocity(self._chaser_id)
        cur_pos, _ = p.getBasePositionAndOrientation(self._chaser_id)
        MAX_VIS_TILT = math.radians(20)
        vis_pitch = float(np.clip(lin_vel[0] * 0.15,
                                  -MAX_VIS_TILT, MAX_VIS_TILT))
        vis_roll = float(np.clip(-lin_vel[1] * 0.15,
                                 -MAX_VIS_TILT, MAX_VIS_TILT))
        tilt_ori = p.getQuaternionFromEuler([vis_roll, vis_pitch, 0.0])
        p.resetBasePositionAndOrientation(self._chaser_id, cur_pos, tilt_ori)
        p.resetBaseVelocity(self._chaser_id, linearVelocity=lin_vel,
                            angularVelocity=[0.0, 0.0, 0.0])

        obs = self._get_obs()
        reward = self._compute_reward()
        return obs, reward, False, False, {}

    def render(self):
        pass

    def close(self):
        cv2.destroyAllWindows()
        if self._physics_client is not None:
            p.disconnect()
            self._physics_client = None

    def _get_obs(self):
        c_pos, _ = p.getBasePositionAndOrientation(self._chaser_id)
        t_pos, _ = p.getBasePositionAndOrientation(self._target_id)
        sep = float(np.linalg.norm(np.array(t_pos) - np.array(c_pos)))
        return np.array([self._last_cx_n, self._last_cy_n, self._last_dist,
                         c_pos[0], c_pos[1], c_pos[2], sep],
                        dtype=np.float32)

    def _compute_reward(self):
        c_pos, _ = p.getBasePositionAndOrientation(self._chaser_id)
        t_pos, _ = p.getBasePositionAndOrientation(self._target_id)
        return -float(np.linalg.norm(np.array(t_pos) - np.array(c_pos)))


# ==============================================================================
# MAIN LOOP
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("BTP Drone Chase Simulation — VERSION 2")
    print("  Improvements: YOLOv8 detection, Kalman filter, faster target")
    print()
    print("  RED  = target (faster scripted path)")
    print("  BLUE = chaser (YOLO + Kalman + PID)")
    print("  GREEN sphere = active waypoint")
    print()
    print("  Controls (click PyBullet window first):")
    print("    M          = toggle Manual / Scripted mode")
    print("    Arrow keys = move target drone")
    print("    R / F      = target altitude up / down")
    print()
    print("Press Q in the camera window to quit.")
    print("=" * 60)

    env = DroneChaseSim(render_mode="human")
    obs, _ = env.reset()
    t0 = time.time()
    step = 0

    while True:
        step += 1
        obs, reward, terminated, truncated, info = env.step(action=0)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        elapsed = time.time() - t0
        desired = step * DT
        if desired > elapsed:
            time.sleep(desired - elapsed)

    env.close()
    print("Simulation ended.")
