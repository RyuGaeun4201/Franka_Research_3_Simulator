# FR3 — bimanual FR3 Isaac Sim env with a pluggable model interface

Ported from the VLF project and reshaped around a clean **model interface** so
different policies / VLMs / scripted controllers can drive the same scene without
touching the Isaac/USD code.

[KO] VLF 시뮬 환경을 가져와 "모델을 쉽게 갈아끼우는 인터페이스" 중심으로 재구성.

## Scene (config/scene.yaml)
Frame: **+X = front** (both robots face +X), **+Z = up**, **Y = lateral**.

- Two FR3 arms, same facing, bases **0.91 m** apart (`right` y<0, `left` y>0),
  mounted on a single grey platform that spans the **table width** and is **flush
  against the table** (`robot.pedestal`). Bases sit **0.07 m** above the table top.
- **FT sensor**: a real **7 cm gap** between the flange (joint-7) and the gripper
  (the `fr3_hand` fixed joint is offset by `ft_sensor_offset`), filled by a
  **yellow cylinder**.
- **Camera mount**: the **official Franka 3D-printable mount**
  (`RealSenseD435_Camera_Mount.STL`, doc R02241) on the hand.
- **Wrist camera = Intel RealSense D435i**, seated on the mount, looking down at
  the table. Calibrated to the official D435i (see below).
- **UMI gripper**: the **original** fin-ray finger from umi-gripper.github.io
  (OnShape), one per FR3 finger — scaled ×`umi_finger_scale` and given a
  **sandpaper-grade friction** grip surface (`umi_grip_friction`).
- A small object on the table for the cameras to see.

## Cameras
`overview` (45° oblique), `front`, `side` (lateral), `topdown` (vertical, table),
and the `wrist` **D435i RGB-D**. All config-driven and exposed on `Observation`
(`rgb_overview/front/side/topdown`, `rgb_wrist`, `depth_wrist`).

### Wrist D435i calibration
Official D435i intrinsics are exported to
`assets/cameras/d435i_wrist_calibration.json` and available at runtime as
`env.wrist_intrinsics` (the 3×3 K):
- 1280×720, **69° × 42°** FOV, fx=fy≈931, cx=640, cy=360.
- Distortion **= 0** (the real D435i streams are factory-rectified). To emulate
  raw-lens barrel curvature, set `cameras.wrist.distortion_coeffs` (Brown-Conrady).

## Run (use the Isaac Sim python, NOT system python)
```bash
SH=/PublicHDD2/ryugaeun/isaacsim-4.5/python.sh

# build the scene + save the two debug plots
$SH scripts/debug_cameras.py
#   -> video/debug_wrist_rgbd.png   (wrist D435i RGB + Depth)
#   -> video/debug_scene_views.png  (front / side / overview / top-down)
```
The `.usd` assets are prebuilt and committed; the source meshes
(`assets/umi_orig/finray_finger.obj`, `assets/franka_cam_mount/*.STL`) are kept so
they can be re-converted with `omni.kit.asset_converter` if a mesh ever changes.
Headless only (no X display); results are saved to `video/`.

## The model interface (fr3/model_interface.py + fr3/env.py)
```python
from fr3.model_interface import BaseModel, Action, register_model

@register_model("my_policy")
class MyPolicy(BaseModel):
    def reset(self, obs): ...
    def act(self, obs) -> Action:
        # obs: rgb_overview/front/side/topdown, rgb_wrist, depth_wrist,
        #      joint_positions{arm}, eef_pose{arm}, instruction
        return Action(joint_positions={"right": q_right, "left": q_left})
```
Rollout:
```python
from fr3.env import boot_simulation, FR3Env
from fr3.model_interface import make_model
import yaml
sim = boot_simulation(headless=True)            # MUST come first
env = FR3Env(yaml.safe_load(open("config/scene.yaml")))
env.run(make_model("hold"), steps=100)          # 'hold' / 'random_joint' built in
sim.close()
```
`fr3/model_interface.py` and `fr3/geometry.py` are **pure Python** (no Isaac), so
models and math are unit-testable without a simulator.

## Files
```
config/scene.yaml          # scene geometry, cameras, attachments, calibration knobs
fr3/scene.py               # BimanualFR3Scene: robots+platform+table+FT gap+mount+D435i+UMI fingers
fr3/cameras.py             # FixedCamera + WristCamera (RGB-D, table-aim) + mounts
fr3/env.py                 # FR3Env: obs/action loop, D435i calibration, boot_simulation()
fr3/model_interface.py     # BaseModel + registry + Observation/Action (pure python)
fr3/geometry.py            # quat/rotation helpers (pure python)
fr3/isaac_compat.py        # isaacsim.* / omni.isaac.* import shim
fr3/video_recorder.py      # headless frame -> mp4/png via ffmpeg
scripts/debug_cameras.py   # build scene + save the two debug plots
assets/umi_orig/           # original UMI fin-ray finger (OBJ + USD)
assets/franka_cam_mount/   # official Franka RealSenseD435 camera mount (STL + USD)
assets/cameras/            # d435i_wrist_calibration.json
```

**Gotchas (Isaac 4.5), learned the hard way:** the URDF importer's async mesh
conversion + a `<mesh scale>` attr cause `Used null prim` (use
`omni.kit.asset_converter` instead, scale baked into the mesh); RTX won't draw material-less
meshes; a referenced mesh's material must live **inside** its default prim or it's
dropped; a wrist camera needs `set_camera_view` (not a hand-quat + `set_world_pose`)
and a small **near-clip** (default clipped the table to black).
