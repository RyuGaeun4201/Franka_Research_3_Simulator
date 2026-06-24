"""
fr3.env
=======
``FR3Env`` — the runtime that any model drives. It owns the Isaac ``World``, the
:class:`fr3.scene.BimanualFR3Scene`, and the two debug cameras, and exposes a
clean ``reset() -> Observation`` / ``step(Action) -> Observation`` loop plus a
``run(model, steps)`` convenience.

IMPORTANT: a ``SimulationApp`` must already be constructed before this module's
Isaac-touching methods run (use :func:`boot_simulation` first). Importing the
module is side-effect free.

[KO] 모델이 구동하는 런타임. Isaac World + 장면 + 디버그 카메라 2개를 소유하고,
     reset()->Observation / step(Action)->Observation 루프와 run(model,steps) 편의를 제공.
     ★Isaac 을 건드리는 메서드 호출 전에 SimulationApp 이 먼저 생성돼 있어야 함★(boot_simulation).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import isaac_compat as ic
from .scene import BimanualFR3Scene, get_prim_world_pose
from .cameras import (FixedCamera, WristCamera, orbit_eye,
                      fr3_official_wrist_mount, manual_wrist_mount)
from .model_interface import Observation, Action, BaseModel


def boot_simulation(headless: bool = True):
    """Construct the SimulationApp FIRST. Returns the sim_app handle.

    [KO] 무엇보다 먼저 SimulationApp 생성(이후에야 omni.*/pxr import 가능). sim_app 반환.
    """
    SimulationApp = ic.get_simulation_app_cls()
    return SimulationApp({"headless": bool(headless)})


class FR3Env:
    """Bimanual FR3 environment with two debug cameras and a model loop.

    [KO] 디버그 카메라 2개 + 모델 루프를 가진 양팔 FR3 환경.
    """

    def __init__(self, cfg: dict, settle_steps: int = 8):
        self.cfg = cfg
        sim = cfg.get("sim", {})
        World = ic.World()
        self.world = World(
            physics_dt=sim.get("physics_dt", 1.0 / 60.0),
            rendering_dt=sim.get("rendering_dt", 1.0 / 60.0),
            stage_units_in_meters=1.0,
        )
        # scene
        self.scene = BimanualFR3Scene(self.world, cfg).build()
        self.world.reset()
        self.scene.set_home_pose()
        for _ in range(int(settle_steps)):
            self.world.step(render=False)

        # cameras (created after reset so render products exist)
        ccfg = cfg.get("cameras", {})

        # --- overview: a 45-degree oblique view of the WHOLE scene -----------
        # centre between the robots (x~0) and the table front, around mid-height.
        # [KO] 오버뷰: 전체 장면을 45도 사선으로 보는 뷰. 로봇(x~0)과 테이블 앞 사이를
        #      중심으로, 중간 높이를 바라본다.
        ocfg = ccfg.get("overview", {})
        tcfg_t = self.scene.cfg.get("table", {})
        center = ocfg.get("center", [
            0.5 * (tcfg_t.get("front_gap", 0.25) + tcfg_t.get("depth", 0.6) / 2.0),
            0.0,
            self.scene.table_top + 0.15,
        ])
        eye = orbit_eye(center,
                        elevation_deg=float(ocfg.get("elevation_deg", 45.0)),
                        azimuth_deg=float(ocfg.get("azimuth_deg", -40.0)),
                        distance=float(ocfg.get("distance", 2.4)))
        self.cam_overview = FixedCamera(
            eye=eye, target=center,
            prim_path=ocfg.get("prim_path", "/World/cam_overview"),
            resolution=ocfg.get("resolution", (640, 480)),
        ).initialize()

        # --- front: a camera facing the robots' front, whole scene in view ---
        # [KO] 프론트: 로봇 정면을 바라보는 카메라(전체가 보이게).
        fcfg = ccfg.get("front", {})
        fcenter = fcfg.get("center", [0.35, 0.0, 0.5])
        feye = orbit_eye(fcenter,
                         elevation_deg=float(fcfg.get("elevation_deg", 12.0)),
                         azimuth_deg=float(fcfg.get("azimuth_deg", 0.0)),
                         distance=float(fcfg.get("distance", 3.2)))
        self.cam_front = FixedCamera(
            eye=feye, target=fcenter,
            prim_path=fcfg.get("prim_path", "/World/cam_front"),
            resolution=fcfg.get("resolution", (640, 480)),
        ).initialize()

        # --- side: a lateral (along-Y) view of the scene ---------------------
        # [KO] 측면: Y축 옆에서 본 장면.
        scfg = ccfg.get("side", {})
        scenter = scfg.get("center", [0.35, 0.0, 0.5])
        seye = orbit_eye(scenter,
                         elevation_deg=float(scfg.get("elevation_deg", 12.0)),
                         azimuth_deg=float(scfg.get("azimuth_deg", -90.0)),
                         distance=float(scfg.get("distance", 3.6)))
        self.cam_side = FixedCamera(
            eye=seye, target=scenter,
            prim_path=scfg.get("prim_path", "/World/cam_side"),
            resolution=scfg.get("resolution", (640, 480)),
        ).initialize()

        # --- top-down: straight down (vertical) onto the table ---------------
        # [KO] top-down: 테이블을 ★위에서 수직으로★ 내려다보는 뷰.
        tdcfg = ccfg.get("topdown", {})
        tdc = tdcfg.get("center", [
            tcfg_t.get("front_gap", 0.25) + tcfg_t.get("depth", 0.6) / 2.0,  # table centre x
            0.0, self.scene.table_top])
        tdh = float(tdcfg.get("height", 1.6))
        self.cam_topdown = FixedCamera(
            eye=[float(tdc[0]), float(tdc[1]), float(tdc[2]) + tdh],
            target=[float(tdc[0]), float(tdc[1]), float(tdc[2])],
            prim_path=tdcfg.get("prim_path", "/World/cam_topdown"),
            resolution=tdcfg.get("resolution", (640, 480)),
        ).initialize()

        # --- wrist: official FR3 hand mount (aims at the grasp point) --------
        wcfg = ccfg.get("wrist", {})
        self.wrist_arm = cfg.get("robot", {}).get("wrist_cam_arm", "right")
        self._wrist_arms = (["right", "left"] if self.wrist_arm == "both"
                            else [self.wrist_arm])
        # SINGLE SOURCE OF TRUTH for the camera position: robot.d435_xyz — used by
        # BOTH the visible D435i body (scene.py) and this wrist sensor, so moving
        # that one value moves both. (cameras.wrist.mount_xyz kept only as fallback.)
        # [KO] 카메라 위치 단일 소스 = robot.d435_xyz. 보이는 D435i 본체(scene.py)와 손목 센서가
        #      모두 이 값을 써서 하나만 바꾸면 둘 다 움직인다.
        _cam_xyz = cfg.get("robot", {}).get("d435_xyz", wcfg.get("mount_xyz", (0.05, 0.0, 0.035)))
        # the sensor (lens) sits a bit in FRONT of the D435i body box, so the camera
        # is NOT inside the box (which would render its black interior).
        # [KO] 센서(렌즈)는 D435i 본체 박스보다 살짝 앞에 -> 카메라가 박스 안(검정)에 안 갇히게.
        _sf = float(wcfg.get("sensor_forward", 0.022))
        cam_pos = [float(_cam_xyz[0]) + _sf, float(_cam_xyz[1]), float(_cam_xyz[2])]
        if wcfg.get("mount", "official_fr3") == "official_fr3":
            p_local, q_local = fr3_official_wrist_mount(
                mount_xyz=cam_pos,
                tcp_z=float(wcfg.get("tcp_z", 0.1034)),
                extra_tilt_deg=float(wcfg.get("extra_tilt_deg", 0.0)))
            # look straight DOWN the hand approach (+Z) at the table, instead of
            # toward the TCP point. [KO] TCP 대신 손 접근축(+Z, 테이블) 정면 아래로 보게.
            if wcfg.get("look_down", False):
                import numpy as _np
                from .geometry import look_at_quat
                p = _np.asarray(p_local, dtype=float)
                q_local = look_at_quat(p, p + _np.array([0.0, 0.0, 1.0]))
        else:
            p_local, q_local = manual_wrist_mount(
                ft_offset=self.scene.ft_offset,
                offset_xyz=wcfg.get("offset_xyz", (0.04, 0.04, -0.04)),
                tilt_deg=float(wcfg.get("tilt_deg", 10.0)))
        print(f"[FR3] wrist cam p_local={np.round(np.asarray(p_local,float),4)} (from robot.d435_xyz)")
        # aim the wrist cam DOWN at the table (default) so it sees the workspace,
        # instead of along the (at home, ~horizontal) gripper approach axis.
        # [KO] 손목 카메라를 ★테이블을 내려다보도록★(기본) -> 워크스페이스가 보이게.
        look_at_table_z = (self.scene.table_top
                           if wcfg.get("look_at_table", True) else None)
        self.cam_wrist = WristCamera(
            hand_path=self.scene.hand_path(self._wrist_arms[0]),
            p_local=p_local, q_local=q_local,
            prim_path="/World/cam_wrist",
            resolution=wcfg.get("resolution", (640, 480)),
            look_at_table_z=look_at_table_z,
            table_forward=float(wcfg.get("table_forward", 0.12)),
        ).initialize()
        # model it as an Intel RealSense D435i: RGB HFOV ~69.4 deg + RGBD depth.
        # [KO] 손목 카메라를 Intel RealSense D435i 로: RGB 수평화각 ~69.4도 + 깊이(RGBD).
        self.cam_wrist.set_horizontal_fov(float(wcfg.get("hfov_deg", 69.4)))
        self.cam_wrist.enable_depth()
        # near clip was clipping the table/object (everything < ~1 m -> black no-hit).
        # set a proper RealSense-like range. [KO] near clip 가 테이블/물체(<~1m)를 잘라 검정으로
        # 만들고 있었음 -> RealSense 유사 범위로 명시 설정.
        try:
            self.cam_wrist.camera.set_clipping_range(
                float(wcfg.get("clip_near", 0.02)), float(wcfg.get("clip_far", 100.0)))
        except Exception as e:
            print(f"[FR3] wrist set_clipping_range failed: {e}")
        # --- D435i intrinsic calibration: compute & export K -----------------
        self.wrist_intrinsics, self.wrist_calibration = self._calibrate_wrist_d435i(wcfg)

        try:
            from isaacsim.core.utils.types import ArticulationAction
        except Exception:
            from omni.isaac.core.utils.types import ArticulationAction
        self._ArticulationAction = ArticulationAction
        self._step = 0

    def _calibrate_wrist_d435i(self, wcfg):
        """Calibrate the wrist camera to the Intel RealSense D435i: official FOV
        (RGB 69x42 deg), nominal pinhole intrinsics K from Isaac, optional
        Brown-Conrady (rational-polynomial) lens distortion, exported to JSON.

        NOTE: the real D435i output streams are factory-RECTIFIED, so the SDK
        reports distortion coeffs ~[0,0,0,0,0] (no curvature). Set
        cameras.wrist.distortion_coeffs to emulate the raw-lens barrel curvature.

        [KO] 손목 카메라를 D435i 로 보정: 공식 FOV(RGB 69x42), Isaac 핀홀 intrinsics K,
             선택적 Brown-Conrady 왜곡, JSON 내보내기. ★실제 D435i 출력은 공장 보정(rectified)
             이라 왜곡계수 ~0(곡률 없음)★. raw 렌즈 곡률을 원하면 distortion_coeffs 설정.
        """
        import json
        cam = self.cam_wrist.camera
        w, h = self.cam_wrist.resolution
        cx, cy = w / 2.0, h / 2.0
        dist = wcfg.get("distortion_coeffs")     # 8 (k1..k6,p1,p2) or 5 (k1,k2,p1,p2,k3)
        model = "none (rectified pinhole = D435i SDK rectified stream)"
        if dist:
            try:
                d = [float(x) for x in dist]
                cam.set_rational_polynomial_properties(float(w), float(h), cx, cy, None, d)
                model = f"rational_polynomial (Brown-Conrady), coeffs={d}"
            except Exception as e:
                print(f"[FR3] wrist distortion set failed: {e}")
        try:
            K = np.asarray(cam.get_intrinsics_matrix(), dtype=float)
        except Exception:
            hf = np.radians(float(wcfg.get("hfov_deg", 69.0)))
            fx = (w / 2.0) / np.tan(hf / 2.0)
            K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1.0]])
        fx, fy = float(K[0, 0]), float(K[1, 1])
        hfov = float(np.degrees(2 * np.arctan((w / 2.0) / fx)))
        vfov = float(np.degrees(2 * np.arctan((h / 2.0) / fy)))
        calib = {
            "model": "Intel RealSense D435i (wrist, simulated)", "stream": "color/RGB",
            "resolution": [int(w), int(h)],
            "fx": round(fx, 3), "fy": round(fy, 3),
            "cx": round(float(K[0, 2]), 3), "cy": round(float(K[1, 2]), 3),
            "K": [[round(v, 4) for v in row] for row in K.tolist()],
            "hfov_deg": round(hfov, 2), "vfov_deg": round(vfov, 2),
            "official_fov_spec_deg": {"rgb": [69, 42], "depth": [87, 58]},
            "depth_units_m": 1.0,
            "distortion_model": model,
            "distortion_coeffs": [float(x) for x in (dist or [0, 0, 0, 0, 0])],
            "note": "D435i streams are factory-rectified; official distortion ~0.",
        }
        import os as _os
        out = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                            "assets", "cameras", "d435i_wrist_calibration.json")
        _os.makedirs(_os.path.dirname(out), exist_ok=True)
        json.dump(calib, open(out, "w"), indent=2)
        print(f"[FR3] D435i wrist calib -> {out}")
        print(f"      {w}x{h}  fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}  "
              f"HFOV={hfov:.1f} VFOV={vfov:.1f}  dist={model}")
        return K, calib

    # ---- observation -------------------------------------------------------
    def get_observation(self, instruction: Optional[str] = None) -> Observation:
        """Update the wrist cam, capture both cameras, gather robot state.

        [KO] 손목 카메라를 현재 손 포즈로 갱신 -> 두 카메라 캡처 + 로봇 상태 수집.
        """
        self.cam_wrist.update()
        # one render step so the offscreen buffers are fresh
        self.world.step(render=True)
        stage = ic.get_current_stage()
        joints, poses = {}, {}
        for arm, art in self.scene.arms.items():
            try:
                joints[arm] = np.asarray(art.get_joint_positions(), dtype=np.float32)
            except Exception:
                joints[arm] = np.zeros(7, dtype=np.float32)
            pose = get_prim_world_pose(stage, self.scene.hand_path(arm))
            poses[arm] = pose if pose is not None else (np.zeros(3), np.array([1, 0, 0, 0.0]))
        return Observation(
            rgb_overview=self.cam_overview.capture_rgb(),
            rgb_front=self.cam_front.capture_rgb(),
            rgb_side=self.cam_side.capture_rgb(),
            rgb_topdown=self.cam_topdown.capture_rgb(),
            rgb_wrist=self.cam_wrist.capture_rgb(),
            depth_wrist=self.cam_wrist.capture_depth(),
            joint_positions=joints,
            eef_pose=poses,
            step=self._step,
            instruction=instruction,
        )

    # ---- loop --------------------------------------------------------------
    def reset(self) -> Observation:
        self.world.reset()
        self.scene.set_home_pose()
        for _ in range(8):
            self.world.step(render=False)
        self._step = 0
        return self.get_observation()

    def apply_action(self, action: Action):
        """Send per-arm joint-position targets (padded/truncated to ndof).

        [KO] 팔별 관절위치 목표 전송(ndof 에 맞춰 패딩/절단). None 인 팔은 건드리지 않음.
        """
        for arm, art in self.scene.arms.items():
            q = action.joint_positions.get(arm)
            if q is None or art is None:
                continue
            try:
                n = art.num_dof
                qq = np.zeros(n, dtype=np.float32)
                k = min(n, len(q))
                qq[:k] = np.asarray(q, dtype=np.float32)[:k]
                art.apply_action(self._ArticulationAction(joint_positions=qq))
            except Exception:
                pass

    def step(self, action: Action, sim_substeps: int = 1) -> Observation:
        self.apply_action(action)
        for _ in range(int(sim_substeps)):
            self.world.step(render=False)
        self._step += 1
        return self.get_observation(instruction=None)

    def run(self, model: BaseModel, steps: int = 100, recorder=None):
        """Roll a model out for `steps` steps; optionally record top-down frames.

        [KO] 모델을 steps 만큼 굴린다. recorder 주면 top-down 프레임을 mp4 로 녹화.
        """
        obs = self.reset()
        model.reset(obs)
        for _ in range(int(steps)):
            action = model.act(obs)
            obs = self.step(action)
            if recorder is not None:
                recorder.add(obs.rgb_overview)
        return obs

    def close(self):
        pass
