"""
fr3.model_interface
====================
The plug-in interface: a single ``BaseModel`` contract that any policy / VLM /
scripted controller implements, plus a tiny name registry so models are
selectable by string (e.g. from a CLI or config).

A model sees an :class:`Observation` (two camera RGBs + per-arm joint state +
EEF poses + optional text instruction) and returns an :class:`Action`
(per-arm joint-position targets and optional gripper command). The
:class:`fr3.env.FR3Env` applies the action and produces the next observation —
so swapping models never touches the scene/Isaac code.

This module is PURE python (no Isaac/USD), so models can be imported, unit
tested, and developed without a simulator.

[KO] "모델 갈아끼우기" 인터페이스. 어떤 정책/VLM/스크립트든 BaseModel 하나만 구현하면 된다.
     모델은 Observation(카메라 2장 + 팔별 관절상태 + EEF 포즈 + 선택적 지시문)을 보고
     Action(팔별 관절목표 + 선택적 그리퍼 명령)을 돌려준다. FR3Env 가 이를 적용해 다음
     관측을 만든다 -> 모델을 바꿔도 장면/Isaac 코드는 건드리지 않는다.
     이 파일은 순수 python(Isaac/USD 의존 없음) -> 시뮬레이터 없이 import/단위테스트 가능.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

from .geometry import quat_to_rotmat, rotmat_to_quat, yaw_quat  # pure-python helpers


# --------------------------------------------------------------------------- #
# SE3 helpers (pure python)
# --------------------------------------------------------------------------- #
def pose_to_se3(position, quat_wxyz) -> np.ndarray:
    """(pos[3], quat wxyz[4]) -> 4x4 homogeneous SE3. [KO] 위치+쿼터니언 -> 4x4 SE3."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rotmat(quat_wxyz)
    T[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
    return T


def se3_to_pos_quat(T):
    """4x4 SE3 -> (pos[3], quat wxyz[4]). [KO] 4x4 SE3 -> 위치+쿼터니언."""
    T = np.asarray(T, dtype=np.float64)
    return T[:3, 3].copy(), rotmat_to_quat(T[:3, :3])


# --------------------------------------------------------------------------- #
# Observation / Action
# --------------------------------------------------------------------------- #
@dataclass
class Observation:
    """One step of what a model sees.

    [KO] 모델이 한 스텝에 보는 것.
    """
    rgb_overview: np.ndarray                 # (H, W, 3) uint8  45-deg oblique scene view
    rgb_front: np.ndarray                    # (H, W, 3) uint8  front-facing scene view
    rgb_side: np.ndarray                     # (H, W, 3) uint8  side (lateral) scene view
    rgb_topdown: np.ndarray                  # (H, W, 3) uint8  top-down (vertical) table view
    rgb_wrist: np.ndarray                    # (H, W, 3) uint8  RealSense D435i wrist cam (RGB)
    depth_wrist: np.ndarray                  # (H, W) float32 [m]  D435i wrist cam depth (the D in RGBD)
    joint_positions: Dict[str, np.ndarray]   # arm -> (ndof,)  관절각
    eef_pose: Dict[str, tuple]               # arm -> (pos[3], quat_wxyz[4])
    step: int = 0
    instruction: Optional[str] = None        # optional language goal  지시문(선택)


@dataclass
class Action:
    """What a model commands. Per-arm joint-position targets (None = hold).

    [KO] 모델의 명령. 팔별 관절위치 목표(None=현 자세 유지). gripper: -1=열기 권장,
         +1=닫기 권장, None=변화없음 (env 가 해석).
    """
    joint_positions: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    gripper: Dict[str, Optional[float]] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# BaseModel contract + registry
# --------------------------------------------------------------------------- #
class BaseModel:
    """Implement this to drive the FR3 env. Stateless models can ignore reset().

    [KO] 이걸 구현하면 FR3 env 를 제어할 수 있다. 상태 없는 모델은 reset() 무시 가능.
    """

    name: str = "base"

    def reset(self, obs: "Observation") -> None:
        """Called once at episode start. [KO] 에피소드 시작 시 1회 호출."""
        pass

    def act(self, obs: "Observation") -> "Action":
        """Map an observation to an action. [KO] 관측 -> 행동 매핑(필수 구현)."""
        raise NotImplementedError


_REGISTRY: Dict[str, Callable[..., BaseModel]] = {}


def register_model(name: str):
    """Decorator: register a model class/factory under `name`.

    [KO] 데코레이터: 모델 클래스/팩토리를 name 으로 등록.
    """
    def deco(factory: Callable[..., BaseModel]):
        key = name.lower()
        if key in _REGISTRY:
            raise KeyError(f"model '{name}' already registered")
        _REGISTRY[key] = factory
        return factory
    return deco


def make_model(name: str, **kwargs) -> BaseModel:
    """Instantiate a registered model by name. [KO] 등록된 모델을 이름으로 생성."""
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(f"unknown model '{name}'. available: {sorted(_REGISTRY)}")
    return _REGISTRY[key](**kwargs)


def list_models():
    """List registered model names. [KO] 등록된 모델 이름 목록."""
    return sorted(_REGISTRY)


# --------------------------------------------------------------------------- #
# Reference models (stubs you can copy from)
# --------------------------------------------------------------------------- #
@register_model("hold")
class HoldModel(BaseModel):
    """Holds the current joint configuration (no-op). Good for a static render.

    [KO] 현재 관절 자세를 그대로 유지(무동작). 정적 렌더/디버그에 적합.
    """
    name = "hold"

    def act(self, obs: Observation) -> Action:
        return Action(joint_positions={a: q.copy() for a, q in obs.joint_positions.items()})


@register_model("random_joint")
class RandomJointModel(BaseModel):
    """Small random walk around the start pose — a sanity-check 'it moves' model.

    [KO] 시작 자세 주변 작은 랜덤워크. "움직인다"는 것만 확인하는 점검용 모델.
    """
    name = "random_joint"

    def __init__(self, scale: float = 0.05, seed: int = 0):
        self.scale = float(scale)
        self.rng = np.random.default_rng(seed)
        self._home: Dict[str, np.ndarray] = {}

    def reset(self, obs: Observation) -> None:
        self._home = {a: q.copy() for a, q in obs.joint_positions.items()}

    def act(self, obs: Observation) -> Action:
        out = {}
        for a, q in obs.joint_positions.items():
            base = self._home.get(a, q)
            out[a] = base + self.scale * self.rng.standard_normal(q.shape)
        return Action(joint_positions=out)


# --------------------------------------------------------------------------- #
# RobotController — joint / TCP(SE3) level control over a live FR3Env
# --------------------------------------------------------------------------- #
class RobotController:
    """Imperative control API over a live :class:`fr3.env.FR3Env` (one arm at a
    time): read joint angles / TCP SE3, move to joint targets, move the TCP to an
    SE3 pose via IK (official FR3 Lula solver), open/close the gripper.

    Isaac is imported lazily inside methods, so importing this module stays
    simulator-free. Pass an already-built FR3Env.

    [KO] 살아있는 FR3Env 에 대한 명령형 제어 API(한 팔씩):
         - get_joint_positions(arm)        : 관절 각도 반환
         - get_tcp_se3(arm)                : TCP(fr3_hand_tcp)의 SE3(4x4) 반환
         - move_to_joint_positions(arm, q) : 관절 위치로 이동
         - move_tcp_se3(arm, T)            : TCP 를 SE3 로 이동(Lula IK)
         - set_gripper(arm, opening)       : 그리퍼 개폐
    """

    # the real grasp point (fr3_hand_tcp) is offset from the IK model's fr3_hand
    # frame by the FT gap + the nominal hand->tcp distance, along the approach (+Z).
    _HAND_TO_TCP = 0.1034   # fr3_hand -> fr3_hand_tcp [m] (FR3 asset)

    def __init__(self, env):
        self.env = env
        self._ik = {}      # arm -> ArticulationKinematicsSolver (cached)

    # ---- reads -------------------------------------------------------------
    def get_joint_positions(self, arm: str = "right") -> np.ndarray:
        """Return the arm's 7 joint angles [rad]. [KO] 관절 각도 7개 반환."""
        q = np.asarray(self.env.scene.arms[arm].get_joint_positions(), dtype=np.float64)
        return q[:7]

    def get_tcp_se3(self, arm: str = "right"):
        """Return the TCP (fr3_hand_tcp) world pose as a 4x4 SE3 (includes the FT
        gap). [KO] TCP(fr3_hand_tcp)의 월드 SE3(4x4) 반환(FT 간격 포함)."""
        from .scene import get_prim_world_pose
        from . import isaac_compat as ic
        pose = get_prim_world_pose(ic.get_current_stage(),
                                   f"{self.env.scene.arm_path[arm]}/fr3_hand_tcp")
        return None if pose is None else pose_to_se3(pose[0], pose[1])

    # ---- moves -------------------------------------------------------------
    def move_to_joint_positions(self, arm: str, q, steps: int = 80, gripper=None,
                                render: bool = True, on_step=None) -> np.ndarray:
        """Drive the arm to joint targets ``q`` (7) and step physics. ``gripper``:
        each-finger opening [m] (None = unchanged). ``on_step()`` is called every
        step (e.g. to record a frame). [KO] 관절 목표로 이동(+물리 스텝)."""
        art = self.env.scene.arms[arm]
        try:
            from isaacsim.core.utils.types import ArticulationAction
        except Exception:
            from omni.isaac.core.utils.types import ArticulationAction
        n = art.num_dof
        full = np.asarray(art.get_joint_positions(), dtype=np.float32)
        qk = np.asarray(q, dtype=np.float32).reshape(-1)
        full[:min(7, qk.shape[0])] = qk[:7]
        if gripper is not None and n >= 9:
            full[7] = full[8] = float(gripper)
        act = ArticulationAction(joint_positions=full)
        for _ in range(int(steps)):
            art.apply_action(act)
            self.env.world.step(render=render)
            if on_step is not None:
                on_step()
        return self.get_joint_positions(arm)

    def set_gripper(self, arm: str, opening: float, steps: int = 40,
                    render: bool = True, on_step=None):
        """Open/close the 2-finger gripper to ``opening`` [m] each. [KO] 그리퍼 개폐."""
        if self.env.scene.arms[arm].num_dof < 9:
            return
        return self.move_to_joint_positions(arm, self.get_joint_positions(arm),
                                            steps=steps, gripper=opening,
                                            render=render, on_step=on_step)

    def move_tcp_se3(self, arm: str, target_se3, steps: int = 120, gripper=None,
                     render: bool = True, on_step=None):
        """Move the TCP to a world **SE3 pose (4x4 homogeneous matrix)** via IK,
        then drive there. Returns the reached joint angles, or None if IK failed.
        (Build the matrix with :func:`pose_to_se3`.)

        [KO] TCP 를 월드 ★SE3(4x4 동차행렬)★ 로 IK 이동. (행렬은 pose_to_se3 로 생성)
        """
        T = np.asarray(target_se3, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"move_tcp_se3 expects a 4x4 SE3 matrix, got shape {T.shape}")
        position, quat = se3_to_pos_quat(T)
        # compensate IK-model(fr3_hand) -> real TCP offset along the approach (+Z).
        approach = quat_to_rotmat(quat) @ np.array([0.0, 0.0, 1.0])
        off = float(self.env.scene.ft_offset) + self._HAND_TO_TCP
        ik_target = position - off * approach
        solver = self._ik_solver(arm)
        action, ok = solver.compute_inverse_kinematics(
            target_position=ik_target, target_orientation=quat)
        if not ok:
            print(f"[FR3] IK failed ({arm}) -> pos={np.round(position, 3)}")
            return None
        q = np.asarray(action.joint_positions, dtype=np.float64).reshape(-1)
        return self.move_to_joint_positions(arm, q[:7], steps=steps, gripper=gripper,
                                            render=render, on_step=on_step)

    # ---- IK solver (official FR3 Lula config) ------------------------------
    def _ik_solver(self, arm: str):
        if arm in self._ik:
            return self._ik[arm]
        import os
        from isaacsim.robot_motion.motion_generation import (
            LulaKinematicsSolver, ArticulationKinematicsSolver)
        from isaacsim.core.utils.extensions import get_extension_path_from_name
        mg = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        cfg = os.path.join(mg, "motion_policy_configs", "FR3")
        ik = LulaKinematicsSolver(
            robot_description_path=os.path.join(cfg, "rmpflow", "fr3_robot_description.yaml"),
            urdf_path=os.path.join(cfg, "fr3.urdf"))
        bp = self.env.scene.base_pose[arm]                 # arm spawn pose
        ik.set_robot_base_pose(np.asarray(bp["pos"], dtype=np.float64),
                               yaw_quat(bp.get("yaw", 0.0)).astype(np.float64))
        art_ik = ArticulationKinematicsSolver(self.env.scene.arms[arm], ik, "fr3_hand")
        self._ik[arm] = art_ik
        return art_ik
