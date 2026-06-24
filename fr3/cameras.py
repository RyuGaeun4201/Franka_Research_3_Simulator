"""
fr3.cameras
===========
Two debug cameras:

  * TopDownCamera — fixed, looks straight down at the two robots + table.
  * WristCamera   — rigidly follows a gripper. Mounted relative to the *gripper
    origin* (= hand link + ft_sensor_offset along +Z), offset (x,y,z) and tilted
    ~10 deg toward the gripper centreline.

Both expose ``initialize()`` (after world.reset()) and ``capture_rgb() ->
(H,W,3) uint8``. The wrist camera also has ``update()`` to re-pin it to the
current hand pose before each capture (so it follows when a model moves the arm).

[KO] 디버그용 카메라 두 개:
     - TopDownCamera : 고정, 두 로봇+테이블을 위에서 수직으로 내려다봄.
     - WristCamera   : gripper(손)를 따라감. gripper 원점(=손 + ft_sensor_offset(+Z)) 기준
                       (x,y,z) 오프셋 + gripper 중심축 쪽으로 약 10도 기울임.
     둘 다 initialize()(world.reset 이후) 와 capture_rgb()->(H,W,3) uint8 제공.
     WristCamera.update() 는 매 캡처 전에 현재 손 포즈로 카메라를 다시 고정(팔이 움직이면 따라감).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import isaac_compat as ic
from .geometry import look_at_quat, quat_mul, quat_to_rotmat, axis_angle_quat
from .scene import get_prim_world_pose


# fr3_hand_tcp grasp point along +Z of the hand frame (from the FR3 USD asset).
# [KO] FR3 에셋 기준 fr3_hand_tcp(파지점)는 손 좌표계 +Z 로 0.1034m.
FR3_TCP_Z = 0.1034


def fr3_official_wrist_mount(mount_xyz=(0.05, 0.0, 0.035), tcp_z=FR3_TCP_Z,
                            extra_tilt_deg=0.0):
    """Mount transform (p_local, q_local) in the fr3_hand frame for the OFFICIAL
    Franka FR3 hand camera mount (RealSense-style bracket on the hand body).

    The camera body sits at ``mount_xyz`` on the hand and its optical axis aims
    at the grasp point (fr3_hand_tcp, ``+tcp_z`` along the hand's +Z approach
    axis) — i.e. it looks down/forward at the fingertips, like the real mount.
    ``extra_tilt_deg`` adds a small pitch about the hand X axis for fine-tuning.

    NOTE: the Isaac FR3 asset has NO built-in camera-mount prim, so this encodes
    the physical bracket geometry in the hand frame; tweak ``mount_xyz`` to match
    your exact hardware mount.

    [KO] 공식 Franka FR3 손 카메라 mount(RealSense 브래킷) 변환을 손(fr3_hand) 좌표계로 반환.
         카메라 본체는 손 위 mount_xyz 에 있고, 광축은 파지점(fr3_hand_tcp, +Z 로 tcp_z)을
         바라본다 -> 실제 mount 처럼 손끝을 내려다봄. extra_tilt_deg 는 미세조정용 pitch.
         ★Isaac FR3 에셋엔 mount prim 이 없어 브래킷 기하를 손 좌표계로 직접 인코딩★ -> 실제
         하드웨어 mount 에 맞게 mount_xyz 를 조정하면 됨.
    """
    p = np.asarray(mount_xyz, dtype=np.float64).reshape(3)
    target = np.array([0.0, 0.0, float(tcp_z)], dtype=np.float64)   # grasp point on +Z axis
    q = look_at_quat(p, target)
    if abs(float(extra_tilt_deg)) > 1e-9:
        q = quat_mul(q, axis_angle_quat([1.0, 0.0, 0.0], np.radians(float(extra_tilt_deg))))
    return p, q


def manual_wrist_mount(ft_offset=0.065, offset_xyz=(0.04, 0.04, -0.04), tilt_deg=10.0):
    """Legacy mount: offset from the FT-shifted gripper origin + tilt toward the
    gripper centreline. Returns (p_local, q_local) in the hand frame.

    [KO] (구) mount: FT 로 앞당겨진 gripper 원점 기준 오프셋 + 중심축 쪽 tilt. (p_local,q_local) 반환.
    """
    off = np.asarray(offset_xyz, dtype=np.float64).reshape(3)
    p = np.array([0.0, 0.0, float(ft_offset)], dtype=np.float64) + off
    f0 = np.array([0.0, 0.0, 1.0])
    lateral = np.array([off[0], off[1], 0.0])
    ln = np.linalg.norm(lateral)
    lateral = lateral / ln if ln > 1e-9 else np.array([0.0, 1.0, 0.0])
    t = np.radians(float(tilt_deg))
    forward = np.cos(t) * f0 - np.sin(t) * lateral
    return p, look_at_quat(p, p + forward)


class _BaseCamera:
    def __init__(self, prim_path: str, resolution: Sequence[int]):
        self.prim_path = prim_path
        self.resolution = tuple(int(v) for v in resolution)
        self.camera = None

    def initialize(self):
        # [KO] world.reset() 이후 호출해야 렌더 산출물이 생긴다.
        self.camera.initialize()
        return self

    def capture_rgb(self) -> np.ndarray:
        rgba = self.camera.get_rgba()
        if rgba is None or rgba.size == 0:
            w, h = self.resolution
            return np.zeros((h, w, 3), dtype=np.uint8)
        return np.asarray(rgba)[..., :3].astype(np.uint8)

    # ---- depth (RGBD) ------------------------------------------------------
    def enable_depth(self):
        """Turn on the per-pixel depth (distance-to-image-plane) annotator.

        [KO] 픽셀별 깊이(이미지평면까지 거리) 주석기 켜기 -> RGBD 의 D.
        """
        for fn in ("add_distance_to_image_plane_to_frame",
                   "add_distance_to_camera_to_frame"):
            if hasattr(self.camera, fn):
                try:
                    getattr(self.camera, fn)()
                    self._depth_on = True
                    return self
                except Exception as e:
                    print(f"[FR3] {fn} failed: {e}")
        print("[FR3] depth annotator not available on this camera")
        return self

    def capture_depth(self) -> np.ndarray:
        """Return an (H, W) float32 depth map in metres (0 where no hit).

        [KO] (H,W) float32 깊이맵[m] 반환(미적중은 0).
        """
        w, h = self.resolution
        depth = None
        if hasattr(self.camera, "get_depth"):
            try:
                depth = self.camera.get_depth()
            except Exception:
                depth = None
        if depth is None:
            try:
                frame = self.camera.get_current_frame()
                depth = frame.get("distance_to_image_plane", None)
            except Exception:
                depth = None
        if depth is None or np.size(depth) == 0:
            return np.zeros((h, w), dtype=np.float32)
        depth = np.asarray(depth, dtype=np.float32)
        depth[~np.isfinite(depth)] = 0.0      # inf/nan (sky/no-hit) -> 0
        return depth

    def set_horizontal_fov(self, hfov_deg: float):
        """Set the horizontal field of view (keeps focal length, adjusts aperture).

        [KO] 수평 화각 설정(초점거리 유지, 수평 aperture 조정). D435i RGB ~69.4도.
        """
        try:
            f = float(self.camera.get_focal_length())
            ha = 2.0 * f * np.tan(np.radians(float(hfov_deg)) / 2.0)
            self.camera.set_horizontal_aperture(ha)
            # keep the same FOV-per-pixel vertically (aperture scales with aspect)
            w, h = self.resolution
            self.camera.set_vertical_aperture(ha * (h / float(w)))
        except Exception as e:
            print(f"[FR3] set_horizontal_fov failed: {e}")
        return self


def orbit_eye(center, elevation_deg, azimuth_deg, distance):
    """World eye position on an orbit around `center`: `elevation_deg` above the
    horizontal, `azimuth_deg` around +Z (0=+X, 90=+Y), at radius `distance`.

    [KO] center 주위 궤도상의 카메라 위치. elevation=수평 위로의 각, azimuth=+Z 둘레 각
         (0=+X, 90=+Y), distance=반경. 45도 사선 전체뷰 등에 사용.
    """
    center = np.asarray(center, dtype=np.float64).reshape(3)
    el = np.radians(float(elevation_deg))
    az = np.radians(float(azimuth_deg))
    horiz = float(distance) * np.cos(el)
    vert = float(distance) * np.sin(el)
    return center + np.array([horiz * np.cos(az), horiz * np.sin(az), vert])


class FixedCamera(_BaseCamera):
    """A fixed camera defined by an eye position and a look-at target.

    Used for the overview view (e.g. a 45-degree oblique shot of the whole
    scene). Aim once at construction; it does not move.

    [KO] eye(카메라 위치) + target(바라볼 점)으로 정의되는 고정 카메라. 전체 장면을
         45도 사선으로 내려다보는 오버뷰 등에 사용. 생성 시 한 번 조준하고 고정.
    """

    def __init__(self, eye, target, prim_path="/World/cam_overview",
                 resolution=(640, 480)):
        super().__init__(prim_path, resolution)
        Camera = ic.Camera()
        eye = [float(v) for v in np.asarray(eye, dtype=np.float64).reshape(3)]
        tgt = [float(v) for v in np.asarray(target, dtype=np.float64).reshape(3)]
        self.eye, self.target = eye, tgt
        self.camera = Camera(prim_path=prim_path,
                             position=np.asarray(eye, dtype=np.float32),
                             resolution=self.resolution)
        try:
            ic.set_camera_view(eye=eye, target=tgt, camera_prim_path=prim_path)
        except Exception as e:
            print(f"[FR3] overview set_camera_view failed ({e}); using look_at quat.")
            self.camera.set_world_pose(np.asarray(eye, dtype=np.float32),
                                       look_at_quat(eye, tgt).astype(np.float32))


class WristCamera(_BaseCamera):
    """Wrist camera that rigidly follows a gripper.

    The mount is given as a precomputed (``p_local``, ``q_local``) pose in the
    ``fr3_hand`` frame — build it with :func:`fr3_official_wrist_mount` (official
    FR3 hand mount, aims at the grasp point) or :func:`manual_wrist_mount`.

    [KO] gripper(손)를 강체로 따라가는 손목 카메라. 장착은 손(fr3_hand) 좌표계의
         (p_local, q_local) 로 주어진다 -> fr3_official_wrist_mount(공식 mount, 파지점 조준)
         또는 manual_wrist_mount 로 생성.
    """

    def __init__(self, hand_path: str, p_local, q_local,
                 prim_path="/World/cam_wrist", resolution=(640, 480),
                 look_at_table_z=None, table_forward=0.12):
        super().__init__(prim_path, resolution)
        self.hand_path = hand_path
        self.p_local = np.asarray(p_local, dtype=np.float64).reshape(3)
        self.q_local = np.asarray(q_local, dtype=np.float64).reshape(4)
        # if set, the camera AIMS DOWN at the table (world z = look_at_table_z),
        # slightly forward (table_forward in +X), instead of along the hand axis.
        # [KO] 설정 시 손 축 대신 ★테이블(world z)을 내려다보도록★ 조준(+X 로 살짝 앞).
        self.look_at_table_z = look_at_table_z
        self.table_forward = float(table_forward)
        Camera = ic.Camera()
        self.camera = Camera(prim_path=prim_path, resolution=self.resolution)
        self.update()   # set an initial world pose from the current hand pose

    def update(self):
        """Re-pin the camera to the current hand world pose (call before capture).

        [KO] 현재 손(hand) 월드 포즈로 카메라를 다시 고정. 캡처 직전 호출.
        """
        stage = ic.get_current_stage()
        pose = get_prim_world_pose(stage, self.hand_path)
        if pose is None:
            return
        hand_pos, hand_quat = pose
        R = quat_to_rotmat(hand_quat)
        world_pos = hand_pos + R @ self.p_local
        if self.look_at_table_z is not None:
            # aim down-forward at the table surface so the wrist cam sees the table.
            # Use Isaac's set_camera_view (correct optical-axis convention) — a
            # hand-computed quat + set_world_pose aims the camera wrong in Isaac.
            # [KO] 테이블을 내려다보게. Isaac set_camera_view(광축 규약 정확) 사용 —
            #      수동 quat + set_world_pose 는 Isaac 에서 카메라가 엉뚱하게 조준됨.
            target = [float(world_pos[0] + self.table_forward), float(world_pos[1]),
                      float(self.look_at_table_z)]
            try:
                ic.set_camera_view(eye=[float(v) for v in world_pos],
                                   target=target, camera_prim_path=self.prim_path)
                return
            except Exception as e:
                print(f"[FR3] wrist set_camera_view failed ({e}); using quat fallback.")
            world_quat = look_at_quat(world_pos, np.asarray(target))
        else:
            world_quat = quat_mul(hand_quat, self.q_local)
        self.camera.set_world_pose(world_pos.astype(np.float32),
                                   world_quat.astype(np.float32))
