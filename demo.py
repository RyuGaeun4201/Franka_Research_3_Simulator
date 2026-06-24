"""
demo.py
=======
Pick up the table object with the RIGHT FR3 arm and record the run to
video/demo.mp4. Uses the joint/TCP-SE3 control API in fr3.model_interface.

RUN: /PublicHDD2/ryugaeun/isaacsim-4.5/python.sh demo.py

[KO] 오른쪽 FR3 팔로 테이블 물체를 집어 올리고 video/demo.mp4 로 저장.
     fr3.model_interface.RobotController 의 관절/TCP(SE3) 제어 API 사용.
     순서: 그리퍼 열기 -> 물체 위 접근 -> 하강 -> 잡기 -> 들어올리기.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import yaml  # noqa: E402
from fr3.env import boot_simulation, FR3Env  # noqa: E402  (SimulationApp first)


def main():
    cfg = yaml.safe_load(open(os.path.join(_HERE, "config", "scene.yaml")))
    sim_app = boot_simulation(headless=cfg.get("sim", {}).get("headless", True))
    sys.stdout.reconfigure(line_buffering=True)

    import numpy as np
    from fr3.model_interface import RobotController, pose_to_se3
    from fr3.video_recorder import VideoRecorder

    env = FR3Env(cfg)
    ctrl = RobotController(env)
    arm = "left"

    rec = VideoRecorder(os.path.join(_HERE, "video", "demo.mp4"), fps=30)

    def grab():
        rec.add(env.cam_front.capture_rgb())   # record the front view each step

    # gripper pointing straight DOWN (TCP +Z -> world -Z): 180deg about world X.
    # [KO] 그리퍼가 수직 아래를 향하는 자세(쿼터니언 wxyz). SE3 회전 부분에 사용.
    DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0])

    # place the object in front of the CHOSEN arm so it is reachable, then settle.
    # [KO] 선택한 팔 앞에 물체를 놓고(닿는 위치) 안정화.
    base_y = float(env.scene.base_pose[arm]["pos"][1])
    env.scene.object.set_world_pose(
        position=np.array([0.45, base_y, env.scene.table_top + 0.08], dtype=np.float32))
    for _ in range(60):
        env.world.step(render=True)
        grab()
    obj_pos = np.asarray(env.scene.object.get_world_pose()[0], dtype=float)
    print(f"[demo] arm={arm}  object at {np.round(obj_pos, 3)}")

    OPEN, CLOSE = 0.04, 0.0          # finger opening [m] each
    APPROACH = 0.26                  # TCP height above the object for pre-grasp
    GRASP = 0.06                     # TCP height for grasp (fin-ray tips reach the object)
    LIFT = 0.34                      # TCP height after grasp

    def above_se3(dz):
        """4x4 SE3 with the gripper pointing down, dz above the object. [KO] SE3 생성."""
        return pose_to_se3(obj_pos + np.array([0.0, 0.0, dz]), DOWN_QUAT)

    # 2) open the gripper
    ctrl.set_gripper(arm, OPEN, steps=20, on_step=grab)
    print("[demo] gripper open")

    # 3) move above the object (gripper pointing straight down) — SE3 input
    ctrl.move_tcp_se3(arm, above_se3(APPROACH), steps=90, gripper=OPEN, on_step=grab)
    print(f"[demo] above object  tcp={np.round(ctrl.get_tcp_se3(arm)[:3,3],3)}")

    # 4) descend to the grasp pose
    ctrl.move_tcp_se3(arm, above_se3(GRASP), steps=80, gripper=OPEN, on_step=grab)
    print(f"[demo] at grasp      tcp={np.round(ctrl.get_tcp_se3(arm)[:3,3],3)}")

    # 5) close the gripper on the object
    ctrl.set_gripper(arm, CLOSE, steps=50, on_step=grab)
    print("[demo] gripper closed")

    # 6) lift
    ctrl.move_tcp_se3(arm, above_se3(LIFT), steps=110, gripper=CLOSE, on_step=grab)
    for _ in range(30):
        env.world.step(render=True); grab()

    final = np.asarray(env.scene.object.get_world_pose()[0], dtype=float)
    lifted = final[2] - obj_pos[2]
    print(f"[demo] object final z={final[2]:.3f} (lifted {lifted*100:.1f} cm) "
          f"-> {'PICKED UP' if lifted > 0.05 else 'NOT lifted'}")

    path = rec.close()
    print(f"[demo] saved -> {path}")

    sys.stdout.flush()
    sim_app.close()


if __name__ == "__main__":
    main()
