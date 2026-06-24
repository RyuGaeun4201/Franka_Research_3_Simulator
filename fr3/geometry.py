"""
fr3.geometry
============
Pure-NumPy rotation helpers (no Isaac/USD). Used to build camera orientations
and compose the wrist-camera mount transform.

[KO] 순수 NumPy 회전 유틸 (Isaac/USD 의존 없음). 카메라 자세 생성 및 손목 카메라
     장착 변환 합성에 사용. 쿼터니언은 모두 scalar-first (w, x, y, z) 규약.
"""

from __future__ import annotations

import numpy as np


def quat_to_rotmat(q) -> np.ndarray:
    """scalar-first quaternion (w, x, y, z) -> 3x3 rotation matrix.

    [KO] 쿼터니언(w,x,y,z) -> 3x3 회전행렬.
    """
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rotmat_to_quat(R) -> np.ndarray:
    """3x3 rotation -> scalar-first quaternion (w, x, y, z), unit-normalized.

    [KO] 3x3 회전행렬 -> 쿼터니언(w,x,y,z). trace 최대 분기로 수치 안정.
    """
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_mul(a, b) -> np.ndarray:
    """Hamilton product of two scalar-first quaternions a*b.

    [KO] 쿼터니언 곱 a*b (회전 합성, scalar-first).
    """
    aw, ax, ay, az = np.asarray(a, dtype=np.float64).reshape(4)
    bw, bx, by, bz = np.asarray(b, dtype=np.float64).reshape(4)
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def axis_angle_quat(axis, angle_rad: float) -> np.ndarray:
    """Quaternion (w,x,y,z) for a rotation of `angle_rad` about unit `axis`.

    [KO] 축(axis) 둘레로 angle_rad 회전하는 쿼터니언(w,x,y,z).
    """
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n
    h = 0.5 * float(angle_rad)
    return np.array([np.cos(h), *(np.sin(h) * axis)], dtype=np.float64)


def yaw_quat(yaw_deg: float) -> np.ndarray:
    """Quaternion (w,x,y,z) for a yaw (about +Z) of `yaw_deg` degrees.

    [KO] +Z축 기준 yaw_deg 회전 쿼터니언(w,x,y,z). 로봇 베이스 자세에 사용.
    """
    return axis_angle_quat([0.0, 0.0, 1.0], np.radians(float(yaw_deg)))


def look_at_quat(eye, target, world_up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera orientation (w,x,y,z) so its -Z looks from `eye` to `target`,
    with +Y roughly up (USD camera convention).

    [KO] 카메라가 eye->target 을 바라보도록(-Z 가 전방, +Y 가 위) 자세 쿼터니언 생성.
         eye==target 등 퇴화 상황은 기본 전방축으로 폴백.
    """
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    forward = target - eye
    n = np.linalg.norm(forward)
    forward = forward / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    up = np.asarray(world_up, dtype=np.float64)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:        # looking straight up/down
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    # camera local axes in world: X=right, Y=up, Z=-forward (looks down -Z)
    R = np.column_stack([right, up, -forward])
    return rotmat_to_quat(R)
