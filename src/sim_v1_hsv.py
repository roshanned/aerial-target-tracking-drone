"""
BTP Project: Aerial Target Detection & Tracking Simulation
==========================================================
Two drones in PyBullet:
  - RED  drone: moving target (fixed base, scripted path)
  - BLUE drone: chaser with front-facing camera + PID flight controller

Stage breakdown:
  Stage 1 - Physics setup, URDF generation, gravity, ground plane
  Stage 2 - Quadcopter PID flight controller (hover + position hold)
  Stage 3 - Onboard camera (gimbal-less, forward-facing)
  Stage 4 - Vision pipeline (HSV red detection, bounding-box + depth)
  Stage 5 - Visual-servo waypoint commander → closes the loop

Run:  python src/sim_v1_hsv.py
Quit: press Q in the camera window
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

# ==============================================================================
# STAGE 1 – GENERATE DRONE URDFs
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
    grass_base = np.array([58, 140, 50], dtype=np.uint8)   # green
    noise = np.random.randint(-15, 15, (size, size, 3), dtype=np.int16)
    img[:] = np.clip(grass_base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # -- Darker dirt patches --
    rng = np.random.RandomState(42)
    for _ in range(8):
        cx, cy = rng.randint(100, size - 100, 2)
        r = rng.randint(40, 90)
        cv2.circle(img, (cx, cy), r, (45, 110, 40), -1)

    # -- Main horizontal road (asphalt) --
    road_w = 60
    y_road = size // 2
    cv2.rectangle(img, (0, y_road - road_w // 2),
                  (size, y_road + road_w // 2), (60, 60, 60), -1)
    # Road edges (white lines)
    cv2.line(img, (0, y_road - road_w // 2), (size, y_road - road_w // 2),
             (200, 200, 200), 2)
    cv2.line(img, (0, y_road + road_w // 2), (size, y_road + road_w // 2),
             (200, 200, 200), 2)
    # Dashed centre line
    for x in range(0, size, 40):
        cv2.line(img, (x, y_road), (x + 20, y_road), (220, 220, 80), 2)

    # -- Vertical cross road --
    x_road = size // 3
    cv2.rectangle(img, (x_road - road_w // 2, 0),
                  (x_road + road_w // 2, size), (60, 60, 60), -1)
    cv2.line(img, (x_road - road_w // 2, 0), (x_road - road_w // 2, size),
             (200, 200, 200), 2)
    cv2.line(img, (x_road + road_w // 2, 0), (x_road + road_w // 2, size),
             (200, 200, 200), 2)
    for y in range(0, size, 40):
        cv2.line(img, (x_road, y), (x_road, y + 20), (220, 220, 80), 2)

    # -- Second vertical road --
    x_road2 = 3 * size // 4
    cv2.rectangle(img, (x_road2 - road_w // 2, 0),
                  (x_road2 + road_w // 2, size), (60, 60, 60), -1)
    cv2.line(img, (x_road2 - road_w // 2, 0), (x_road2 - road_w // 2, size),
             (200, 200, 200), 2)
    cv2.line(img, (x_road2 + road_w // 2, 0), (x_road2 + road_w // 2, size),
             (200, 200, 200), 2)
    for y in range(0, size, 40):
        cv2.line(img, (x_road2, y), (x_road2, y + 20), (220, 220, 80), 2)

    # -- Intersection crosswalk stripes --
    for x_rd in [x_road, x_road2]:
        for i in range(-road_w // 2, road_w // 2, 8):
            cv2.rectangle(img,
                          (x_rd + i, y_road - road_w // 2 - 10),
                          (x_rd + i + 4, y_road - road_w // 2),
                          (230, 230, 230), -1)
            cv2.rectangle(img,
                          (x_rd + i, y_road + road_w // 2),
                          (x_rd + i + 4, y_road + road_w // 2 + 10),
                          (230, 230, 230), -1)

    # -- Small buildings / structures (brown rectangles) --
    for _ in range(6):
        bx, by = rng.randint(50, size - 100, 2)
        bw, bh = rng.randint(30, 70, 2)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (55, 70, 95), -1)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (40, 50, 70), 2)

    cv2.imwrite(path, img)


# ==============================================================================
# STAGE 2 – QUADCOPTER FLIGHT CONTROLLER
# ==============================================================================

class QuadPID:
    """
    Cascade PID for a quadrotor.

    KEY FIX: Collective thrust is applied in WORLD frame (+Z up) so gravity is
    always countered regardless of body tilt. Attitude torques are applied in
    WORLD frame using applyExternalTorque. This prevents the drone from falling
    when it tilts even slightly.

    Outer loop : world-frame XY error  →  desired roll / pitch
    Inner loop : attitude error        →  body torques
    Vertical   : altitude PD           →  collective thrust (world +Z)
    Yaw        : yaw error             →  yaw torque
    """

    MAX_TILT        = math.radians(30)   # was 15° — higher ceiling = more XY force allowed
    MAX_THRUST_MULT = 1.8                 # was 1.6

    def __init__(self, body_id: int, mass: float):
        self.id          = body_id
        self.mass        = mass
        self.hover_force = mass * 9.81

        # ── Gains as INSTANCE vars so debug sliders can override them live ──
        self.KP_XY  = 2.5;   self.KD_XY  = 2.0   # was 0.8/1.2 — much stronger push
        self.KP_ATT = 0.04;  self.KD_ATT = 0.03
        self.KP_ALT = 6.0;   self.KD_ALT = 4.0   # was 3.5/3.0 — faster altitude
        # Yaw torque disabled — camera look-dir is driven by wp_commander.yaw
        # directly, so physically yawing the body is unnecessary and causes spin
        self.KP_YAW = 0.0;   self.KD_YAW = 0.0

    @staticmethod
    def _wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def update(self, wp_pos, wp_yaw):
        pos, ori = p.getBasePositionAndOrientation(self.id)
        rpy      = p.getEulerFromQuaternion(ori)
        vel, av  = p.getBaseVelocity(self.id)
        roll, pitch, yaw = rpy

        # ── 1. Altitude control → collective thrust in WORLD +Z ───────────────
        ez     = wp_pos[2] - pos[2]
        thrust = self.hover_force + self.KP_ALT * ez - self.KD_ALT * vel[2]
        thrust = float(np.clip(thrust, 0.0, self.hover_force * self.MAX_THRUST_MULT))

        # Apply thrust straight up in world frame — works even when tilted
        p.applyExternalForce(self.id, -1,
                             [0.0, 0.0, thrust],
                             [0.0, 0.0, 0.0],
                             p.WORLD_FRAME)

        # ── 2. XY position → desired roll / pitch ─────────────────────────────
        ex = wp_pos[0] - pos[0]
        ey = wp_pos[1] - pos[1]

        # World-frame velocity components for damping
        vx, vy = vel[0], vel[1]

        # World-frame XY force (PD) — this is what actually moves the drone
        # (tilt is visual; this force provides the real horizontal acceleration)
        fx_world = float(np.clip(self.KP_XY * ex - self.KD_XY * vx,
                                 -self.hover_force * math.sin(self.MAX_TILT),
                                  self.hover_force * math.sin(self.MAX_TILT)))
        fy_world = float(np.clip(self.KP_XY * ey - self.KD_XY * vy,
                                 -self.hover_force * math.sin(self.MAX_TILT),
                                  self.hover_force * math.sin(self.MAX_TILT)))

        p.applyExternalForce(self.id, -1,
                             [fx_world, fy_world, 0.0],
                             [0.0, 0.0, 0.0],
                             p.WORLD_FRAME)

        # Project into body-yaw frame for desired lean angles (cosmetic tilt)
        ef =  ex * math.cos(yaw) + ey * math.sin(yaw)
        el = -ex * math.sin(yaw) + ey * math.cos(yaw)

        des_pitch = float(np.clip(self.KP_XY * ef - self.KD_XY * vel[0],
                                  -self.MAX_TILT, self.MAX_TILT))
        des_roll  = float(np.clip(self.KP_XY * el - self.KD_XY * vel[1],
                                  -self.MAX_TILT, self.MAX_TILT))

        # ── 3. No attitude torques ────────────────────────────────────────────
        # World-frame XY forces already move the drone correctly.
        # Attitude torques in WORLD_FRAME mis-map onto Euler axes when the body
        # has any yaw, injecting a net yaw torque that spins the drone forever.
        # Angular damping (set via changeDynamics in reset) keeps the body flat.


# ==============================================================================
# STAGE 3 + 4 – CAMERA & VISION PIPELINE
# ==============================================================================

CAM_W, CAM_H = 320, 240
CAM_FOV      = 75          # degrees, horizontal
CAM_NEAR     = 0.05
CAM_FAR      = 50.0

# Visual-servo gains
KS_YAW  = 0.00015  # pixel x-error → yaw delta  (reduced to stop spinning)
KS_ALT  = 0.0008   # pixel y-error → altitude delta
KS_DIST = 0.020    # depth error   → forward delta
DESIRED_DIST = 2.0  # m – follow distance

def depth_from_buffer(raw: float) -> float:
    """Convert PyBullet normalised depth [0,1] to metric distance (m)."""
    return CAM_FAR * CAM_NEAR / (CAM_FAR - (CAM_FAR - CAM_NEAR) * raw)

def run_vision(bgr_img, depth_buf, seg_buf=None, target_id=-1):
    """
    Detect the RED target in the camera image.

    Uses HSV colour filter + PyBullet segmentation mask to reject false positives
    on obstacles.

    Returns (cx_norm, cy_norm, dist_m, annotated_img) where
      cx_norm, cy_norm ∈ [-1, 1]  (0 = centre)
    or None, None, None if not detected.
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    # Red wraps around H=0/180
    m1 = cv2.inRange(hsv, np.array([  0, 100,  80]), np.array([ 15, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 100,  80]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(m1, m2)

    # Segmentation filter — only keep pixels belonging to the target drone
    if seg_buf is not None and target_id >= 0:
        seg_mask = (seg_buf == target_id).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, seg_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    vis = bgr_img.copy()
    cv2.drawContours(vis, contours, -1, (255, 255, 0), 1)

    if not contours:
        cv2.putText(vis, "SEARCHING...", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return None, None, None, vis

    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 6:
        return None, None, None, vis

    x, y, w, h = cv2.boundingRect(best)
    cx, cy = x + w // 2, y + h // 2

    cx_n = (cx - CAM_W / 2) / (CAM_W / 2)
    cy_n = (cy - CAM_H / 2) / (CAM_H / 2)

    raw_d = depth_buf[cy, cx]
    dist  = depth_from_buffer(float(raw_d))

    cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.circle(vis,    (cx, cy), 4, (0, 255, 0), -1)
    cv2.line(vis,      (CAM_W//2, CAM_H//2), (cx, cy), (0, 200, 255), 1)
    cv2.putText(vis, f"Dist {dist:.2f}m",      (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(vis, f"ex={cx_n:+.2f} ey={cy_n:+.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 200), 1)

    return cx_n, cy_n, dist, vis

# ==============================================================================
# STAGE 4b – TARGET MEMORY (occlusion handling)
# ==============================================================================

class TargetMemory:
    """
    Remembers the target's position and estimates its velocity so the chaser
    can predict where the target went when it's occluded by an obstacle.

    States:
      TRACKING  – target visible, memory is fresh
      PREDICTING – target lost, extrapolating from last known velocity
      SEARCHING  – lost for too long, fly a search pattern
    """

    PREDICT_TIMEOUT = 5.0   # seconds before switching to search mode

    def __init__(self):
        self.last_seen_pos  = None          # np.array [x, y, z]
        self.last_seen_time = 0.0
        self.estimated_vel  = np.zeros(3)   # smoothed velocity
        self.predicted_pos  = None          # extrapolated position
        self.state          = "SEARCHING"   # TRACKING / PREDICTING / SEARCHING
        self._prev_pos      = None
        self._prev_time     = 0.0
        self._vel_alpha     = 0.15          # EMA smoothing — lower = smoother velocity

    def update_visible(self, world_pos, sim_time):
        """Called when vision detects the target. world_pos is [x,y,z]."""
        pos = np.array(world_pos, dtype=float)

        # Estimate velocity from consecutive sightings
        if self._prev_pos is not None and sim_time > self._prev_time:
            dt = sim_time - self._prev_time
            raw_vel = (pos - self._prev_pos) / dt
            self.estimated_vel = (self._vel_alpha * raw_vel +
                                  (1 - self._vel_alpha) * self.estimated_vel)

        self._prev_pos      = pos.copy()
        self._prev_time     = sim_time
        self.last_seen_pos  = pos.copy()
        self.last_seen_time = sim_time
        self.predicted_pos  = pos.copy()
        self.state          = "TRACKING"

    def update_not_visible(self, sim_time):
        """Called when vision does NOT see the target."""
        if self.last_seen_pos is None:
            self.state = "SEARCHING"
            return

        dt_lost = sim_time - self.last_seen_time

        if dt_lost < self.PREDICT_TIMEOUT:
            # Extrapolate using last known velocity
            self.predicted_pos = self.last_seen_pos + self.estimated_vel * dt_lost
            self.predicted_pos[2] = float(np.clip(self.predicted_pos[2], 0.5, 8.0))
            self.state = "PREDICTING"
        else:
            self.state = "SEARCHING"

    def get_target_estimate(self):
        """Returns best guess of target position, or None if searching."""
        if self.state == "TRACKING":
            return self.last_seen_pos.copy()
        elif self.state == "PREDICTING":
            return self.predicted_pos.copy()
        return None


# ==============================================================================
# STAGE 4c – OBSTACLE PROXIMITY SENSOR (raycasts)
# ==============================================================================

class ObstacleProximitySensor:
    """
    Casts rays from the chaser in a fan pattern to detect nearby obstacles.
    Returns repulsive force vectors using a potential-field approach.
    """

    NUM_HORIZONTAL_RAYS = 16
    NUM_VERTICAL_RAYS   = 3     # below, level, above
    DETECT_RANGE        = 4.0   # metres — start avoiding at this distance
    CRITICAL_RANGE      = 0.8   # metres — maximum repulsion
    K_REPULSIVE         = 3.0   # repulsive gain

    def __init__(self, chaser_id, target_id, ground_id, obstacle_ids):
        self.chaser_id    = chaser_id
        self.target_id    = target_id
        self.ground_id    = ground_id
        self.obstacle_ids = set(obstacle_ids)
        # IDs to ignore in raycasts (drones, ground, waypoint marker)
        self.ignore_ids   = {chaser_id, target_id, ground_id}

    def cast_rays(self, chaser_pos, cam_yaw):
        """
        Cast rays in a fan around the chaser. Returns:
          - repulsive_force: np.array [fx, fy, fz] to add to waypoint
          - closest_dist:    distance to nearest obstacle (for HUD)
          - ray_hits:        list of (start, end, hit) for debug drawing
        """
        repulsive = np.zeros(3)
        closest_dist = self.DETECT_RANGE
        ray_hits = []

        pos = np.array(chaser_pos, dtype=float)

        for v_idx in range(self.NUM_VERTICAL_RAYS):
            # Vertical angles: -20°, 0°, +20°
            v_angle = math.radians(-20 + v_idx * 20)

            for h_idx in range(self.NUM_HORIZONTAL_RAYS):
                # Full 360° horizontal coverage
                h_angle = cam_yaw + (2 * math.pi * h_idx / self.NUM_HORIZONTAL_RAYS)

                dx = math.cos(h_angle) * math.cos(v_angle)
                dy = math.sin(h_angle) * math.cos(v_angle)
                dz = math.sin(v_angle)

                ray_end = pos + np.array([dx, dy, dz]) * self.DETECT_RANGE
                result = p.rayTest(pos.tolist(), ray_end.tolist())[0]

                hit_id   = result[0]
                hit_frac = result[2]
                hit_pos  = np.array(result[3])

                # Only react to obstacles (not drones, ground, or nothing)
                if hit_id >= 0 and hit_id not in self.ignore_ids:
                    dist = hit_frac * self.DETECT_RANGE

                    if dist < closest_dist:
                        closest_dist = dist

                    if dist < self.DETECT_RANGE and dist > 0.01:
                        # Repulsive force: stronger as we get closer
                        strength = self.K_REPULSIVE * (
                            1.0 / max(dist, self.CRITICAL_RANGE) -
                            1.0 / self.DETECT_RANGE
                        )
                        # Direction: away from the obstacle
                        away = pos - hit_pos
                        away_norm = np.linalg.norm(away)
                        if away_norm > 0.01:
                            repulsive += strength * (away / away_norm)

                    ray_hits.append((pos.tolist(), hit_pos.tolist(), True))
                else:
                    ray_hits.append((pos.tolist(), ray_end.tolist(), False))

        return repulsive, closest_dist, ray_hits


# ==============================================================================
# STAGE 5 – VISUAL-SERVO WAYPOINT COMMANDER (with obstacle avoidance)
# ==============================================================================

class WaypointCommander:
    """
    Translates camera pixel errors → world-frame waypoint for the PID controller.
    Uses ABSOLUTE positioning: waypoint = chaser_pos + desired_offset_toward_target.

    Now includes:
      - Obstacle avoidance via potential-field repulsive forces
      - Target memory integration for occlusion handling
      - Search pattern when target is lost for too long
    """

    SEARCH_RADIUS = 3.0     # m — orbit radius during search
    SCAN_SPEED    = 3.5     # rad/s — camera 360° scan (~1.8s per revolution)
    ORBIT_SPEED   = 0.4     # rad/s — slow orbit around last known area

    def __init__(self, init_pos):
        self.wp  = np.array(init_pos, dtype=float)
        self.yaw = 0.0          # camera look-direction in world frame
        self.alpha = 0.35       # waypoint smoothing factor
        self._scan_angle    = 0.0   # continuous camera rotation angle
        self._orbit_angle   = 0.0   # orbit position around search centre
        self._search_centre = np.array(init_pos, dtype=float)

    def update(self, cx_n, cy_n, dist_m, chaser_pos, chaser_yaw,
               repulsive_force=None):
        """Compute absolute world-frame waypoint from visual errors."""
        # Yaw correction: nudge camera look-direction toward target
        self.yaw += -KS_YAW * cx_n * (CAM_W / 2)

        # Desired distance: move forward if too far, back if too close
        desired_range = dist_m - DESIRED_DIST

        # Absolute target X/Y: chaser_pos + desired_range along camera yaw
        target_x = chaser_pos[0] + desired_range * math.cos(self.yaw)
        target_y = chaser_pos[1] + desired_range * math.sin(self.yaw)

        # Absolute target Z: chaser_pos[2] adjusted by pixel-Y error
        target_z = chaser_pos[2] + (-KS_ALT * cy_n * (CAM_H / 2))
        target_z = float(np.clip(target_z, 0.5, 8.0))

        # Apply obstacle repulsion to the desired waypoint
        if repulsive_force is not None:
            target_x += repulsive_force[0]
            target_y += repulsive_force[1]
            target_z += repulsive_force[2]
            target_z = float(np.clip(target_z, 0.5, 8.0))

        # Low-pass filter so PID doesn't get jerky commands
        self.wp[0] = self.wp[0] + self.alpha * (target_x - self.wp[0])
        self.wp[1] = self.wp[1] + self.alpha * (target_y - self.wp[1])
        self.wp[2] = self.wp[2] + self.alpha * (target_z - self.wp[2])

        # Reset search state when target is re-acquired
        self._search_centre = self.wp.copy()
        self._scan_angle    = 0.0
        self._orbit_angle   = 0.0

    def update_from_memory(self, predicted_pos, chaser_pos, dt,
                           repulsive_force=None):
        """
        Called when target is NOT visible but memory has a prediction.

        Strategy:
          - FLY toward the predicted position (close the gap)
          - SCAN camera ±90° around the bearing to prediction
            (sweeps side-to-side so we re-acquire even if prediction drifts)
        """
        chaser = np.array(chaser_pos, dtype=float)
        diff   = predicted_pos - chaser
        dist   = np.linalg.norm(diff[:2])

        # Base bearing toward predicted target
        if dist > 0.1:
            base_bearing = math.atan2(diff[1], diff[0])
        else:
            base_bearing = self.yaw

        # Sweep camera ±90° around the bearing to prediction
        self._scan_angle += self.SCAN_SPEED * dt
        sweep = math.sin(self._scan_angle) * math.radians(90)
        self.yaw = base_bearing + sweep

        # Fly toward the predicted position
        target = predicted_pos.copy()

        # Apply obstacle repulsion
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
        """
        Target lost beyond prediction timeout.

        Strategy:
          - CAMERA: fast continuous 360° rotation (scan everything)
          - BODY: slow orbit around the last known area at higher altitude
                  for better visibility
        """
        # ── Camera: fast 360° spin ───────────────────────────────────
        self._scan_angle += self.SCAN_SPEED * dt
        self.yaw = self._scan_angle     # continuous rotation

        # ── Body: slow orbit around last-known centre ────────────────
        self._orbit_angle += self.ORBIT_SPEED * dt
        sx = self._search_centre[0] + self.SEARCH_RADIUS * math.cos(self._orbit_angle)
        sy = self._search_centre[1] + self.SEARCH_RADIUS * math.sin(self._orbit_angle)
        sz = max(self._search_centre[2], 3.0)  # climb higher to see further

        if repulsive_force is not None:
            sx += repulsive_force[0]
            sy += repulsive_force[1]
            sz += repulsive_force[2]
            sz = float(np.clip(sz, 0.5, 8.0))

        alpha = 0.20
        self.wp[0] += alpha * (sx - self.wp[0])
        self.wp[1] += alpha * (sy - self.wp[1])
        self.wp[2] += alpha * (sz - self.wp[2])

    def no_target(self):
        """Legacy fallback — hold position, very slow yaw scan."""
        self.yaw += 0.0008


# ==============================================================================
# GYM ENVIRONMENT
# ==============================================================================

PHYSICS_HZ      = 240          # PyBullet sub-steps per second
CTRL_DECIMATION = 2             # Run vision + waypoint update every N physics steps
DT              = 1.0 / PHYSICS_HZ


class DroneChaseSim(gym.Env):
    """
    Gym-compatible wrapper around the BTP drone chase simulation.

    Observation space : 7-dim float32 vector
        [cx_n, cy_n, dist_m, chaser_x, chaser_y, chaser_z, separation]
        (cx_n / cy_n are 0 when target not visible)

    Action space      : currently unused (the original visual-servo PID logic
        runs automatically inside step()).  Placeholder Discrete(1) so the env
        is already gym-compatible.  Replace with your RL action space later.

    Reward            : negative separation distance (agent should minimise it).
        Override _compute_reward() to customise.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode: str = "human"):
        super().__init__()

        self.render_mode = render_mode

        # Observation: [cx_n, cy_n, dist_m, c_x, c_y, c_z, separation]
        low  = np.array([-1, -1,   0, -20, -20,  0,   0], dtype=np.float32)
        high = np.array([ 1,  1, 50,  20,  20, 20, 40], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Placeholder action space — replace with your RL action space
        self.action_space = spaces.Discrete(1)

        # Internal state (populated by reset / step)
        self._physics_client = None
        self._step_count     = 0

    # ── Gym API ───────────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # Disconnect any existing physics server
        if self._physics_client is not None:
            p.disconnect()

        # ── Initialise simulation (Stage 1) ──────────────────────────────────
        self._physics_client = p.connect(p.GUI if self.render_mode == "human"
                                         else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)

        if self.render_mode == "human":
            # Keep GUI enabled so debug sliders appear
            p.configureDebugVisualizer(p.COV_ENABLE_GUI,                    1)
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW,     0)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,   0)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS,                1)
            p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING,          1)
            p.resetDebugVisualizerCamera(cameraDistance=12,
                                         cameraPitch=-35,
                                         cameraYaw=45,
                                         cameraTargetPosition=[1, 0, 2])

            # ── Live-tuning sliders (PyBullet right-hand panel) ───────────────
            # PID gains
            self._sl_kp_yaw  = p.addUserDebugParameter("KP_YAW(disabled)", 0.0, 0.05, 0.0)
            self._sl_kd_yaw  = p.addUserDebugParameter("KD_YAW(disabled)", 0.0, 0.10, 0.0)
            self._sl_kp_xy   = p.addUserDebugParameter("KP_XY",    0.0,  8.0,   2.5)
            self._sl_kd_xy   = p.addUserDebugParameter("KD_XY",    0.0,  8.0,   2.0)
            self._sl_kp_alt  = p.addUserDebugParameter("KP_ALT",   0.0, 15.0,   6.0)
            self._sl_kd_alt  = p.addUserDebugParameter("KD_ALT",   0.0, 15.0,   4.0)
            # Visual-servo gains
            self._sl_ks_yaw  = p.addUserDebugParameter("KS_YAW",   0.0,  0.002, 0.00015)
            self._sl_ks_dist = p.addUserDebugParameter("KS_DIST",  0.0,  0.10,  0.020)
            self._sl_ks_alt  = p.addUserDebugParameter("KS_ALT",   0.0,  0.005, 0.0008)
            self._sl_des_dist= p.addUserDebugParameter("DES_DIST", 0.5,  8.0,   2.0)

        plane_id = p.loadURDF("plane.urdf")

        # ── Textured ground: grass + roads ────────────────────────────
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

        # Maximum angular damping + hard-zero angular velocity every step
        # so the body is physically incapable of spinning.
        p.changeDynamics(self._chaser_id, -1,
                         linearDamping=0.05,
                         angularDamping=1.0)

        # ── Spawn obstacles (buildings + trees) ──────────────────────────
        # Spread across a ~20×20 m area with plenty of room between them
        self._obstacle_ids = []

        # Buildings — grey boxes scattered widely
        building_defs = [
            # (x,    y,    half_w, half_d, half_h, color)
            ( 2.0,   3.5,  0.40, 0.35, 1.8, [0.55, 0.55, 0.55, 1.0]),
            (-3.0,  -2.0,  0.50, 0.40, 2.2, [0.50, 0.50, 0.52, 1.0]),
            ( 5.5,  -3.0,  0.45, 0.45, 1.5, [0.58, 0.53, 0.50, 1.0]),
            (-2.0,   5.0,  0.35, 0.50, 2.0, [0.52, 0.50, 0.48, 1.0]),
            ( 7.0,   2.0,  0.55, 0.35, 2.5, [0.48, 0.48, 0.50, 1.0]),
            (-5.0,   0.0,  0.40, 0.40, 1.6, [0.53, 0.52, 0.50, 1.0]),
            ( 0.0,  -5.5,  0.45, 0.30, 1.4, [0.56, 0.54, 0.52, 1.0]),
        ]
        for bx, by, hw, hd, hh, col in building_defs:
            vis = p.createVisualShape(p.GEOM_BOX,
                                      halfExtents=[hw, hd, hh],
                                      rgbaColor=col)
            col_shape = p.createCollisionShape(p.GEOM_BOX,
                                               halfExtents=[hw, hd, hh])
            bid = p.createMultiBody(baseMass=0,
                                    baseVisualShapeIndex=vis,
                                    baseCollisionShapeIndex=col_shape,
                                    basePosition=[bx, by, hh])
            self._obstacle_ids.append(bid)

        # Trees — spread out with good spacing (~3-4m between nearest)
        tree_defs = [
            # (x,    y,    trunk_h, canopy_r)
            ( 1.0,  -2.5,  2.0, 0.55),
            ( 3.5,   1.0,  1.8, 0.50),
            (-1.5,   2.5,  2.2, 0.60),
            ( 6.0,  -1.0,  1.6, 0.45),
            (-4.0,   3.0,  2.0, 0.50),
            ( 4.5,   4.5,  1.9, 0.55),
            (-3.0,  -5.0,  1.7, 0.45),
            ( 0.5,   6.0,  2.3, 0.60),
            (-6.0,  -2.5,  1.5, 0.40),
            ( 7.5,  -4.0,  2.1, 0.50),
        ]
        trunk_r = 0.08
        for tx, ty, th, cr in tree_defs:
            # Trunk
            tv = p.createVisualShape(p.GEOM_CYLINDER, radius=trunk_r,
                                     length=th,
                                     rgbaColor=[0.45, 0.28, 0.12, 1.0])
            tc = p.createCollisionShape(p.GEOM_CYLINDER, radius=trunk_r,
                                        height=th)
            tid = p.createMultiBody(baseMass=0,
                                    baseVisualShapeIndex=tv,
                                    baseCollisionShapeIndex=tc,
                                    basePosition=[tx, ty, th / 2])
            self._obstacle_ids.append(tid)

            # Canopy (visual only — collision on trunk is enough)
            cv_shape = p.createVisualShape(p.GEOM_SPHERE, radius=cr,
                                           rgbaColor=[0.15, 0.55, 0.15, 0.9])
            cc_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=cr)
            cid = p.createMultiBody(baseMass=0,
                                    baseVisualShapeIndex=cv_shape,
                                    baseCollisionShapeIndex=cc_shape,
                                    basePosition=[tx, ty, th + cr * 0.6])
            self._obstacle_ids.append(cid)

        # ── Proximity sensor ─────────────────────────────────────────────
        self._prox_sensor = ObstacleProximitySensor(
            self._chaser_id, self._target_id, 0,  # 0 = ground plane
            self._obstacle_ids)

        # ── Target memory ────────────────────────────────────────────────
        self._target_memory = TargetMemory()

        # Waypoint visualiser
        wp_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.12,
                                     rgbaColor=[0.0, 1.0, 0.2, 0.55])
        self._wp_body = p.createMultiBody(baseMass=0,
                                          baseVisualShapeIndex=wp_vis,
                                          basePosition=[0, 0, 2])

        # Controllers
        self._flight_ctrl  = QuadPID(self._chaser_id, DRONE_MASS)
        # Start waypoint partway toward the target so depth error is manageable
        self._wp_commander = WaypointCommander([1.5, 0.0, 2.0])

        # Projection matrix (constant)
        self._proj_matrix = p.computeProjectionMatrixFOV(
            fov=CAM_FOV, aspect=CAM_W / CAM_H,
            nearVal=CAM_NEAR, farVal=CAM_FAR)

        self._step_count = 0
        self._t0         = time.time()

        # Last known vision output (for obs when target not visible)
        self._last_cx_n  = 0.0
        self._last_cy_n  = 0.0
        self._last_dist  = 0.0

        # Manual control state
        self._manual_mode       = False          # toggle with M key
        self._manual_target_pos = np.array([3.0, 0.0, 2.0])  # current manual pos

        obs  = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        """
        Advance the simulation by one physics step.
        The original visual-servo + PID logic runs unchanged.
        `action` is ignored for now — wire it into wp_commander later for RL.
        """
        self._step_count += 1
        t = self._step_count * DT

        # ── Keyboard: toggle manual/scripted mode with M key ─────────────────
        keys = p.getKeyboardEvents()
        KEY_DOWN = p.KEY_IS_DOWN      # 3  – key held
        KEY_TRIG = p.KEY_WAS_TRIGGERED  # 1  – single press

        if keys.get(ord('m'), 0) & KEY_TRIG:
            self._manual_mode = not self._manual_mode
            mode_str = "MANUAL" if self._manual_mode else "SCRIPTED"
            print(f"[Target] Switched to {mode_str} mode")
            # Seed manual pos from current scripted position on switch
            if self._manual_mode:
                cur, _ = p.getBasePositionAndOrientation(self._target_id)
                self._manual_target_pos = np.array(cur, dtype=float)

        # ── Move target ───────────────────────────────────────────────────────
        TARGET_SPEED = 3.0 * DT   # m per physics step (~0.0125 m/step @ 240 Hz)

        if self._manual_mode:
            # Arrow keys: forward/back/left/right  |  R/F: altitude up/down
            if keys.get(p.B3G_UP_ARROW,    0) & KEY_DOWN:  self._manual_target_pos[0] += TARGET_SPEED
            if keys.get(p.B3G_DOWN_ARROW,  0) & KEY_DOWN:  self._manual_target_pos[0] -= TARGET_SPEED
            if keys.get(p.B3G_LEFT_ARROW,  0) & KEY_DOWN:  self._manual_target_pos[1] += TARGET_SPEED
            if keys.get(p.B3G_RIGHT_ARROW, 0) & KEY_DOWN:  self._manual_target_pos[1] -= TARGET_SPEED
            if keys.get(ord('r'), 0) & KEY_DOWN:            self._manual_target_pos[2] += TARGET_SPEED
            if keys.get(ord('f'), 0) & KEY_DOWN:            self._manual_target_pos[2] -= TARGET_SPEED
            # Clamp to safe bounds
            self._manual_target_pos[0] = float(np.clip(self._manual_target_pos[0], -8, 8))
            self._manual_target_pos[1] = float(np.clip(self._manual_target_pos[1], -8, 8))
            self._manual_target_pos[2] = float(np.clip(self._manual_target_pos[2],  0.3, 8))
            tx, ty, tz = self._manual_target_pos
        else:
            # Scripted Lissajous path — wide sweep through the obstacle field
            tx = 1.5 + 4.0 * math.sin(t * 0.20)
            ty = 3.5 * math.sin(t * 0.15)
            tz = 2.2 + 0.6 * math.sin(t * 0.25)

        p.resetBasePositionAndOrientation(
            self._target_id, [tx, ty, tz], [0, 0, 0, 1])

        # ── Read live sliders and push into controllers ───────────────────────
        if self.render_mode == "human":
            self._flight_ctrl.KP_YAW = p.readUserDebugParameter(self._sl_kp_yaw)
            self._flight_ctrl.KD_YAW = p.readUserDebugParameter(self._sl_kd_yaw)
            self._flight_ctrl.KP_XY  = p.readUserDebugParameter(self._sl_kp_xy)
            self._flight_ctrl.KD_XY  = p.readUserDebugParameter(self._sl_kd_xy)
            self._flight_ctrl.KP_ALT = p.readUserDebugParameter(self._sl_kp_alt)
            self._flight_ctrl.KD_ALT = p.readUserDebugParameter(self._sl_kd_alt)
            global KS_YAW, KS_DIST, KS_ALT, DESIRED_DIST
            KS_YAW      = p.readUserDebugParameter(self._sl_ks_yaw)
            KS_DIST     = p.readUserDebugParameter(self._sl_ks_dist)
            KS_ALT      = p.readUserDebugParameter(self._sl_ks_alt)
            DESIRED_DIST= p.readUserDebugParameter(self._sl_des_dist)

        # ── Apply flight controller ───────────────────────────────────────────
        self._flight_ctrl.update(self._wp_commander.wp, self._wp_commander.yaw)

        # ── Vision + waypoint update (every CTRL_DECIMATION steps) ───────────
        if self._step_count % CTRL_DECIMATION == 0:
            c_pos, c_ori = p.getBasePositionAndOrientation(self._chaser_id)
            c_rpy        = p.getEulerFromQuaternion(c_ori)
            yaw          = c_rpy[2]
            sim_time     = self._step_count * DT

            # ── Obstacle proximity sensor (raycasts) ─────────────────────
            repulsive, closest_obs, _ = self._prox_sensor.cast_rays(
                c_pos, self._wp_commander.yaw)

            cam_offset = 0.10
            cam_eye    = [c_pos[0] + cam_offset * math.cos(self._wp_commander.yaw),
                          c_pos[1] + cam_offset * math.sin(self._wp_commander.yaw),
                          c_pos[2]]
            look_at    = [cam_eye[0] + 10.0 * math.cos(self._wp_commander.yaw),
                          cam_eye[1] + 10.0 * math.sin(self._wp_commander.yaw),
                          cam_eye[2]]

            view_matrix = p.computeViewMatrix(cam_eye, look_at, [0, 0, 1])

            # Hide waypoint marker so it never appears in the onboard camera image
            p.changeVisualShape(self._wp_body, -1, rgbaColor=[0.0, 1.0, 0.2, 0.0])
            _, _, rgba, depth_raw, seg_raw = p.getCameraImage(
                CAM_W, CAM_H, view_matrix, self._proj_matrix,
                renderer=p.ER_TINY_RENDERER)
            # Restore waypoint visibility in the GUI
            p.changeVisualShape(self._wp_body, -1, rgbaColor=[0.0, 1.0, 0.2, 0.55])

            bgr = cv2.cvtColor(
                np.array(rgba, dtype=np.uint8).reshape(CAM_H, CAM_W, 4)[:, :, :3],
                cv2.COLOR_RGB2BGR)
            depth_buf = np.array(depth_raw, dtype=np.float32).reshape(CAM_H, CAM_W)
            seg_buf   = np.array(seg_raw, dtype=np.int32).reshape(CAM_H, CAM_W)

            cx_n, cy_n, dist_m, vis_img = run_vision(
                bgr, depth_buf, seg_buf=seg_buf,
                target_id=self._target_id)

            if cx_n is not None:
                # ── Target VISIBLE ───────────────────────────────────────
                self._last_cx_n = cx_n
                self._last_cy_n = cy_n
                self._last_dist = dist_m

                # Estimate world position of target using pixel offset + depth
                # cx_n maps [-1,+1] to [-FOV/2, +FOV/2] bearing offset
                bearing = (self._wp_commander.yaw
                           + cx_n * math.radians(CAM_FOV / 2))
                # cy_n maps [-1,+1] to vertical angle
                v_fov = CAM_FOV * (CAM_H / CAM_W)  # vertical FOV
                elev  = -cy_n * math.radians(v_fov / 2)
                horiz_dist = dist_m * math.cos(elev)
                t_world_est = np.array([
                    c_pos[0] + horiz_dist * math.cos(bearing),
                    c_pos[1] + horiz_dist * math.sin(bearing),
                    c_pos[2] + dist_m * math.sin(elev),
                ])
                self._target_memory.update_visible(t_world_est, sim_time)

                self._wp_commander.update(cx_n, cy_n, dist_m, c_pos, yaw,
                                          repulsive_force=repulsive)
            else:
                # ── Target NOT VISIBLE ───────────────────────────────────
                self._last_cx_n = 0.0
                self._last_cy_n = 0.0
                self._last_dist = 0.0
                self._target_memory.update_not_visible(sim_time)

                ctrl_dt = DT * CTRL_DECIMATION
                predicted = self._target_memory.get_target_estimate()
                if predicted is not None:
                    # Memory has a prediction — fly toward it, scan side-to-side
                    self._wp_commander.update_from_memory(
                        predicted, c_pos, ctrl_dt,
                        repulsive_force=repulsive)
                else:
                    # Totally lost — 360° camera spin + orbit search
                    self._wp_commander.search_pattern(
                        c_pos, ctrl_dt,
                        repulsive_force=repulsive)

            # ── HUD overlay ───────────────────────────────────────────────────
            if self.render_mode == "human":
                c_spd = np.linalg.norm(p.getBaseVelocity(self._chaser_id)[0])
                t_pos, _ = p.getBasePositionAndOrientation(self._target_id)
                sep = np.linalg.norm(np.array(t_pos) - np.array(c_pos))

                _, c_ori2 = p.getBasePositionAndOrientation(self._chaser_id)
                c_rpy2   = p.getEulerFromQuaternion(c_ori2)
                yaw_deg  = math.degrees(c_rpy2[2])
                wp_yaw_deg = math.degrees(self._wp_commander.yaw)
                yaw_err_deg = math.degrees(
                    QuadPID._wrap(self._wp_commander.yaw - c_rpy2[2]))

                mem_state = self._target_memory.state
                # Color-code memory state
                state_colors = {
                    "TRACKING":   (0, 255, 0),
                    "PREDICTING": (0, 200, 255),
                    "SEARCHING":  (0, 0, 255),
                }
                state_col = state_colors.get(mem_state, (200, 200, 200))

                lines = [
                    f"[{'MANUAL' if self._manual_mode else 'SCRIPTED'}] M=toggle",
                    f"Sep:{sep:.2f}m  Spd:{c_spd:.2f}m/s",
                    f"Yaw:{yaw_deg:+.1f}  WPyaw:{wp_yaw_deg:+.1f}",
                    f"Dist:{self._last_dist:.2f}m  DesiredDist:{DESIRED_DIST:.2f}m",
                    f"ObsDist:{closest_obs:.2f}m  Repulse:{np.linalg.norm(repulsive):.2f}",
                    f"Memory: {mem_state}",
                ]
                for i, txt in enumerate(lines):
                    col = state_col if "Memory" in txt else (220, 220, 50)
                    cv2.putText(vis_img, txt, (6, CAM_H - 10 - i * 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
                cv2.imshow("Chaser On-Board Camera", vis_img)

        # ── Update green waypoint marker ──────────────────────────────────────
        p.resetBasePositionAndOrientation(
            self._wp_body,
            self._wp_commander.wp.tolist(),
            p.getQuaternionFromEuler([0, 0, self._wp_commander.yaw]))

        # ── Step physics ──────────────────────────────────────────────────────
        p.stepSimulation()

        # Orientation strategy:
        # - Zero ALL angular velocity each step (roll/pitch rates cross-couple
        #   into yaw through the rotation matrix, causing unavoidable spin when
        #   there are no real rotor torques to cancel it).
        # - Instead, KINEMATICALLY set roll/pitch from current linear velocity
        #   so the body visually tilts like a real drone without physics spin.
        # - Yaw stays locked at 0 (replaces CW/CCW motor yaw cancellation).
        lin_vel, _ = p.getBaseVelocity(self._chaser_id)
        cur_pos, _ = p.getBasePositionAndOrientation(self._chaser_id)
        spd      = math.sqrt(lin_vel[0]**2 + lin_vel[1]**2)
        MAX_VIS_TILT = math.radians(20)
        vis_pitch = float(np.clip( lin_vel[0] * 0.15, -MAX_VIS_TILT, MAX_VIS_TILT))
        vis_roll  = float(np.clip(-lin_vel[1] * 0.15, -MAX_VIS_TILT, MAX_VIS_TILT))
        tilt_ori  = p.getQuaternionFromEuler([vis_roll, vis_pitch, 0.0])
        p.resetBasePositionAndOrientation(self._chaser_id, cur_pos, tilt_ori)
        p.resetBaseVelocity(self._chaser_id,
                            linearVelocity=lin_vel,
                            angularVelocity=[0.0, 0.0, 0.0])

        # ── Build return values ───────────────────────────────────────────────
        obs        = self._get_obs()
        reward     = self._compute_reward()
        terminated = False   # no terminal condition in original sim
        truncated  = False
        info       = {}

        return obs, reward, terminated, truncated, info

    def render(self):
        """Rendering is handled inline (cv2.imshow) when render_mode='human'."""
        pass

    def close(self):
        cv2.destroyAllWindows()
        if self._physics_client is not None:
            p.disconnect()
            self._physics_client = None

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        c_pos, _ = p.getBasePositionAndOrientation(self._chaser_id)
        t_pos, _ = p.getBasePositionAndOrientation(self._target_id)
        sep = float(np.linalg.norm(np.array(t_pos) - np.array(c_pos)))
        return np.array([
            self._last_cx_n,
            self._last_cy_n,
            self._last_dist,
            c_pos[0], c_pos[1], c_pos[2],
            sep,
        ], dtype=np.float32)

    def _compute_reward(self) -> float:
        """Negative separation — override this method to customise RL reward."""
        c_pos, _ = p.getBasePositionAndOrientation(self._chaser_id)
        t_pos, _ = p.getBasePositionAndOrientation(self._target_id)
        sep = float(np.linalg.norm(np.array(t_pos) - np.array(c_pos)))
        return -sep


# ==============================================================================
# MAIN LOOP  (mirrors the original script exactly)
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("BTP Drone Chase Simulation")
    print("  RED  = target (scripted path)")
    print("  BLUE = chaser (visual servo + PID)")
    print("  GREEN sphere = active waypoint")
    print()
    print("  TARGET CONTROL (click PyBullet window first):")
    print("    M          = toggle Manual / Scripted mode")
    print("    Arrow UP   = target moves forward  (+X)")
    print("    Arrow DOWN = target moves backward (-X)")
    print("    Arrow LEFT = target moves left     (+Y)")
    print("    Arrow RIGHT= target moves right    (-Y)")
    print("    R / F      = target altitude up / down")
    print()
    print("Press Q in the camera window to quit.")
    print("=" * 60)

    env  = DroneChaseSim(render_mode="human")
    obs, _ = env.reset()
    t0   = time.time()
    step = 0

    while True:
        step += 1

        obs, reward, terminated, truncated, info = env.step(action=0)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Real-time pacing
        elapsed = time.time() - t0
        desired = step * DT
        if desired > elapsed:
            time.sleep(desired - elapsed)

    env.close()
    print("Simulation ended.")