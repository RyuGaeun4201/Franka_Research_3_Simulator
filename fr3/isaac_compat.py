"""
vlf.isaac_compat
================
Thin compatibility layer that resolves Isaac Sim symbols across versions.

Isaac Sim renamed most of its Python API between the 2022/2023 line
(`omni.isaac.*`) and the 4.x / 5.x line (`isaacsim.*`). Rather than hard-code
one, we resolve each symbol from a list of candidate import paths and fall back
gracefully.

IMPORTANT: every function here imports lazily, because Isaac's `omni.*` / `pxr`
modules only become importable AFTER `SimulationApp(...)` has been constructed
(done first thing in scripts/run_collection.py). Importing this file by itself
is safe and side-effect free.

[KO] Isaac Sim 버전 차이를 흡수하는 얇은 호환 계층.
     Isaac 은 구버전(omni.isaac.*)과 신버전(isaacsim.*)에서 API 이름을 대거 바꿨다.
     그래서 각 심볼을 "후보 import 경로 목록"에서 먼저 되는 것으로 해석한다.
     ★중요: 모든 함수가 지연(lazy) import★ -> omni.*/pxr 는 SimulationApp 생성 후에야
     import 되므로, 이 파일 자체를 import 하는 것은 부작용 없이 안전하다.
"""

from __future__ import annotations  # 지연 타입 평가

import importlib  # 문자열 경로로 모듈을 동적 import 하기 위함
from typing import Optional


def _first(*specs: str):
    """
    Return the first importable object among "module:attr" candidates.
    If `attr` is empty, the module itself is returned.

    [KO] "모듈:속성" 후보들 중 "처음으로 import 에 성공하는 것"을 반환.
         attr 가 비어 있으면 모듈 자체를 반환. 모두 실패하면 모은 에러를 합쳐 ImportError.
    """
    errors = []  # 후보별 실패 사유 누적(전부 실패 시 보고용)
    for spec in specs:
        mod_name, _, attr = spec.partition(":")  # "a.b.c:Name" -> ("a.b.c","Name")
        try:
            mod = importlib.import_module(mod_name)        # 모듈 동적 import 시도
            return getattr(mod, attr) if attr else mod     # 속성 있으면 그 속성, 없으면 모듈
        except Exception as exc:  # ImportError, AttributeError, omni runtime errors
            errors.append(f"  {spec}: {type(exc).__name__}: {exc}")  # 실패 기록
            continue              # 다음 후보로
    raise ImportError(
        "None of the candidate imports succeeded:\n" + "\n".join(errors)  # 전부 실패
    )


# --------------------------------------------------------------------------- #
# SimulationApp -- MUST be created before anything else in the entry script.
# --------------------------------------------------------------------------- #
def get_simulation_app_cls():
    # [KO] SimulationApp 클래스 해석(신버전 isaacsim, 구버전 omni.isaac.kit). 진입점에서 가장 먼저 사용.
    return _first("isaacsim:SimulationApp", "omni.isaac.kit:SimulationApp")


# --------------------------------------------------------------------------- #
# Core scene API (resolved lazily after SimulationApp exists)
# --------------------------------------------------------------------------- #
def World():
    # [KO] World 클래스(시뮬레이션 컨테이너) 해석
    return _first("isaacsim.core.api:World", "omni.isaac.core:World")


def DynamicCuboid():
    # [KO] 동적(물리 영향 받는) 큐브 클래스 해석 -> 조작 대상 물체에 사용
    return _first(
        "isaacsim.core.api.objects:DynamicCuboid",
        "omni.isaac.core.objects:DynamicCuboid",
    )


def FixedCuboid():
    # [KO] 고정(움직이지 않는) 큐브 클래스 해석 -> 테이블에 사용
    return _first(
        "isaacsim.core.api.objects:FixedCuboid",
        "omni.isaac.core.objects:FixedCuboid",
    )


def VisualCuboid():
    # [KO] 충돌/물리 없는 시각용 큐브 클래스 해석(디버그 표식 등)
    return _first(
        "isaacsim.core.api.objects:VisualCuboid",
        "omni.isaac.core.objects:VisualCuboid",
    )


def VisualSphere():
    # [KO] 충돌/물리 없는 시각용 구 클래스 해석(파지 시나리오의 둥근 물체용)
    return _first("isaacsim.core.api.objects:VisualSphere", "omni.isaac.core.objects:VisualSphere")


def VisualCylinder():
    # [KO] 시각용 원기둥 클래스 해석
    return _first("isaacsim.core.api.objects:VisualCylinder", "omni.isaac.core.objects:VisualCylinder")


def VisualCone():
    # [KO] 시각용 원뿔 클래스 해석
    return _first("isaacsim.core.api.objects:VisualCone", "omni.isaac.core.objects:VisualCone")


def VisualCapsule():
    # [KO] 시각용 캡슐 클래스 해석
    return _first("isaacsim.core.api.objects:VisualCapsule", "omni.isaac.core.objects:VisualCapsule")


def SingleArticulation():
    """Single-robot articulation wrapper (new name first, then legacy).

    [KO] 단일 로봇 articulation(관절 묶음) 래퍼 해석. 신버전 이름 우선, 구버전 폴백.
    """
    return _first(
        "isaacsim.core.prims:SingleArticulation",
        "omni.isaac.core.articulations:Articulation",
    )


def SingleRigidPrim():
    # [KO] 단일 강체 prim 래퍼 해석(물리 파지 시 물체의 속도/포즈 제어용)
    return _first("isaacsim.core.prims:SingleRigidPrim", "omni.isaac.core.prims:RigidPrim")


def Camera():
    # [KO] 카메라 센서 클래스 해석
    return _first("isaacsim.sensors.camera:Camera", "omni.isaac.sensor:Camera")


# --------------------------------------------------------------------------- #
# Utility functions
# --------------------------------------------------------------------------- #
def get_assets_root_path() -> Optional[str]:
    # Isaac Sim 6.0 moved this to isaacsim.storage.native (104 uses in examples);
    # older releases keep it under isaacsim.core.utils.nucleus / omni.isaac.core.
    # [KO] Isaac 에셋 서버(Nucleus) 루트 경로 반환. 버전마다 위치가 달라 여러 후보를 순서대로 시도.
    fn = _first(
        "isaacsim.storage.native:get_assets_root_path",
        "isaacsim.storage.native.nucleus:get_assets_root_path",
        "isaacsim.core.utils.nucleus:get_assets_root_path",
        "omni.isaac.core.utils.nucleus:get_assets_root_path",
    )
    return fn()  # 해석된 함수를 실제 호출해 경로 문자열 반환


def add_reference_to_stage(usd_path: str, prim_path: str):
    # [KO] 외부 USD 파일을 스테이지의 지정 prim 경로에 "참조"로 끌어다 붙인다(로봇 스폰 등에 사용).
    fn = _first(
        "isaacsim.core.utils.stage:add_reference_to_stage",
        "isaacsim.core.experimental.utils.stage:add_reference_to_stage",
        "omni.isaac.core.utils.stage:add_reference_to_stage",
    )
    return fn(usd_path=usd_path, prim_path=prim_path)


def get_current_stage():
    # [KO] 현재 활성 USD 스테이지 객체 반환(메시/포즈 조회의 출발점)
    fn = _first(
        "isaacsim.core.utils.stage:get_current_stage",
        "isaacsim.core.experimental.utils.stage:get_current_stage",
        "omni.isaac.core.utils.stage:get_current_stage",
    )
    return fn()


def create_prim(*args, **kwargs):
    # [KO] 임의 타입의 USD prim 생성 헬퍼(버전별 경로 해석 후 그대로 위임)
    fn = _first(
        "isaacsim.core.utils.prims:create_prim",
        "omni.isaac.core.utils.prims:create_prim",
    )
    return fn(*args, **kwargs)


def set_camera_view(eye, target, camera_prim_path):
    # [KO] Isaac 의 표준 헬퍼로 카메라를 eye->target 방향으로 정확히 조준(직접 쿼터니언 계산 안 함).
    fn = _first(
        "isaacsim.core.utils.viewports:set_camera_view",
        "omni.isaac.core.utils.viewports:set_camera_view",
    )
    return fn(eye=eye, target=target, camera_prim_path=camera_prim_path)
