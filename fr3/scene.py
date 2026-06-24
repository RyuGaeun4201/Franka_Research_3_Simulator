"""
fr3.scene
=========
Bimanual FR3 scene with the requested layout:

  * two FR3 arms, BOTH facing +X (same front direction), bases 0.91 m apart in Y;
  * a table 0.25 m in front of the base plane, with the robot bases 0.07 m above
    the table top;
  * an FT sensor on joint 7 that pushes the gripper 0.065 m further forward
    (+Z of the hand) — modelled as a visual spacer + a shifted "gripper origin";
  * a small object on the table for the cameras to look at.

All Isaac/pxr imports are lazy (inside methods) so importing this module needs
no running simulator.

[KO] 요청한 배치의 양팔 FR3 장면:
     - FR3 두 대 모두 +X 정면, base 간격 0.91m(Y),
     - 테이블은 base 평면 앞 0.25m, base 는 테이블 윗면보다 0.07m 위,
     - 7번 joint 의 FT 센서로 gripper 가 +Z(접근축)로 0.065m 더 나감(시각 스페이서 + gripper 원점 이동),
     - 카메라가 바라볼 테이블 위 물체 하나.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from . import isaac_compat as ic
from .geometry import yaw_quat

# project root (…/FR3) so we can resolve asset paths (assets/umi_orig/…, assets/franka_cam_mount/…)
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_PKG_DIR)


# FR3 asset locations vary between Isaac versions; try in order, fall back to Panda.
# [KO] FR3 에셋 경로는 버전마다 달라 후보를 순서대로 시도, 최후엔 Panda 폴백.
_FR3_USD_CANDIDATES = [
    "/Isaac/Robots/FrankaRobotics/FrankaFR3/fr3.usd",       # Isaac Sim 6.0
    "/Isaac/Robots/Franka/FR3/fr3.usd",                     # older 4.x layout
    "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd",  # Panda fallback 6.0
    "/Isaac/Robots/Franka/franka.usd",                      # Panda fallback older
]


def resolve_fr3_usd(explicit: Optional[str] = None) -> str:
    """Resolve a usable FR3 (or fallback Franka) USD path on the asset server.

    [KO] 에셋 서버에서 실제 존재하는 FR3(없으면 Panda) USD 경로를 골라 반환.
    """
    if explicit:
        return explicit
    root = ic.get_assets_root_path()
    if root is None:
        raise RuntimeError(
            "Could not resolve the Isaac asset root (Nucleus). Set "
            "`robot.fr3_usd` to a local USD path in config/scene.yaml."
        )
    try:
        import omni.client
        for sub in _FR3_USD_CANDIDATES:
            url = root + sub
            res, _ = omni.client.stat(url)
            if res == omni.client.Result.OK:
                print(f"[FR3] resolved robot USD: {url}")
                return url
        print(f"[FR3] WARNING: no FR3/Franka candidate found on {root}; "
              f"falling back to {_FR3_USD_CANDIDATES[0]}")
    except Exception as e:
        print(f"[FR3] omni.client probe skipped ({e}); using first candidate.")
    return root + _FR3_USD_CANDIDATES[0]


def get_prim_world_pose(stage, prim_path: str):
    """Return (pos[3], quat_wxyz[4]) world pose of a prim via UsdGeom.XformCache.

    [KO] prim 의 월드 포즈(pos, quat[w,x,y,z]) 반환. 손목 카메라가 손(hand)을 따라가게 할 때 사용.
    """
    from pxr import UsdGeom, Usd
    from .geometry import rotmat_to_quat
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return None
    m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
    t = m.ExtractTranslation()
    R = np.array([[m[0][0], m[1][0], m[2][0]],
                  [m[0][1], m[1][1], m[2][1]],
                  [m[0][2], m[1][2], m[2][2]]], dtype=np.float64)  # USD is row-vector -> transpose
    pos = np.array([t[0], t[1], t[2]], dtype=np.float64)
    return pos, rotmat_to_quat(R)


class BimanualFR3Scene:
    """Spawns the table, two FR3 arms (same facing), FT-sensor spacers, object.

    Arms are keyed ``right`` (y<0) and ``left`` (y>0). After ``build()`` +
    ``world.reset()`` the articulations live in ``self.arms[...]``.

    [KO] 테이블 + 같은 정면의 FR3 두 대 + FT 센서 스페이서 + 물체를 스폰.
         두 팔은 right(y<0)/left(y>0) 로 구분. build()+world.reset() 후 self.arms 에 채워짐.
    """

    def __init__(self, world, cfg: dict):
        self.world = world
        self.cfg = cfg
        rcfg = cfg.get("robot", {})
        self.usd_path = resolve_fr3_usd(rcfg.get("fr3_usd"))
        self.eef_link = rcfg.get("eef_link", "fr3_hand")
        _low = self.usd_path.lower()
        if ("panda" in _low or _low.endswith("franka.usd")) and self.eef_link == "fr3_hand":
            self.eef_link = "panda_hand"
            print("[FR3] Panda asset detected -> eef_link switched to 'panda_hand'")
        self.fingers = tuple(rcfg.get("fingers", ("fr3_leftfinger", "fr3_rightfinger")))
        self.ft_offset = float(rcfg.get("ft_sensor_offset", 0.065))

        # --- geometry (see module docstring) -------------------------------
        tcfg = cfg.get("table", {})
        self.table_top = float(tcfg.get("top_height", 0.40))
        self.base_z = self.table_top + float(rcfg.get("base_above_table", 0.07))
        sep = float(rcfg.get("base_separation", 0.91))
        yaw = float(rcfg.get("facing_yaw_deg", 0.0))
        # both bases on the x=0 plane, split along Y; both share the same yaw.
        self.base_pose = {
            "right": {"pos": [0.0, -sep / 2.0, self.base_z], "yaw": yaw},
            "left":  {"pos": [0.0, +sep / 2.0, self.base_z], "yaw": yaw},
        }
        self.arm_path = {"right": "/World/FR3_right", "left": "/World/FR3_left"}
        self.arms: dict = {"right": None, "left": None}
        self.object = None
        self.object_prim_path = "/World/manip_object"

    # ---- prim paths --------------------------------------------------------
    def hand_path(self, arm: str) -> str:
        return f"{self.arm_path[arm]}/{self.eef_link}"

    # ---- build -------------------------------------------------------------
    def build(self):
        """Add ground, table, pedestals, both arms, FT spacers, object, lights.

        [KO] 바닥/테이블/받침대/양팔/FT 스페이서/물체/조명 추가. world.reset() 전에 호출.
        """
        self._add_table_and_props()
        self._spawn_arms()
        self._add_lights()
        return self

    def _add_table_and_props(self):
        FixedCuboid = ic.FixedCuboid()
        VisualCuboid = ic.VisualCuboid()
        DynamicCuboid = ic.DynamicCuboid()
        self.world.scene.add_default_ground_plane()

        tcfg = self.cfg.get("table", {})
        depth = float(tcfg.get("depth", 0.6))
        width = float(tcfg.get("width", 1.4))
        front_gap = float(tcfg.get("front_gap", 0.25))
        cx = front_gap + depth / 2.0                      # near edge at x=front_gap
        self.world.scene.add(FixedCuboid(
            prim_path="/World/table", name="table",
            position=np.array([cx, 0.0, self.table_top / 2.0], dtype=np.float32),
            scale=np.array([depth, width, self.table_top], dtype=np.float32),
            color=np.array(tcfg.get("color", [0.4, 0.28, 0.2]), dtype=np.float32),
        ))

        # ONE grey mounting platform under both bases: spans the TABLE WIDTH (Y) and
        # is FLUSH against the table's near edge (its +X face at front_gap, no gap).
        # [KO] 두 base 아래 ★하나의 회색 받침대★: 테이블 너비(Y)만큼 넓히고, 앞면(+X)을 테이블
        #      near edge(front_gap)에 딱 붙여 간격이 없게. 높이 floor->base_z.
        if self.cfg.get("robot", {}).get("pedestal", True):
            ped_back = float(self.cfg.get("robot", {}).get("pedestal_back", -0.15))  # behind the bases
            ped_depth = front_gap - ped_back            # back .. table near edge (flush)
            ped_cx = (ped_back + front_gap) / 2.0
            self.world.scene.add(FixedCuboid(
                prim_path="/World/pedestal", name="pedestal",
                position=np.array([ped_cx, 0.0, self.base_z / 2.0], dtype=np.float32),
                scale=np.array([ped_depth, width, self.base_z], dtype=np.float32),
                color=np.array([0.3, 0.3, 0.33], dtype=np.float32),
            ))

        ocfg = self.cfg.get("object", {})
        osz = float(ocfg.get("size", 0.06))
        opos = ocfg.get("position",
                        [front_gap + 0.15, 0.0, self.table_top + osz / 2.0])  # table front-centre
        self.object = self.world.scene.add(DynamicCuboid(
            prim_path=self.object_prim_path, name="manip_object",
            position=np.array(opos, dtype=np.float32),
            scale=np.array([osz, osz, osz], dtype=np.float32),
            color=np.array(ocfg.get("color", [0.1, 0.5, 0.9]), dtype=np.float32),
            mass=float(ocfg.get("mass", 0.1)),
        ))

    def _spawn_arms(self):
        Articulation = ic.SingleArticulation()
        for arm, bp in self.base_pose.items():
            ic.add_reference_to_stage(self.usd_path, self.arm_path[arm])
            self._extend_gripper(arm)   # insert the FT-sensor gap BEFORE wrapping the articulation
            self.arms[arm] = self.world.scene.add(Articulation(
                prim_path=self.arm_path[arm], name=f"fr3_{arm}",
                position=np.array(bp["pos"], dtype=np.float32),
                orientation=yaw_quat(bp["yaw"]).astype(np.float32),
            ))
            self._attach_ft_sensor(arm)
            self._attach_camera_mount(arm)
            self._attach_umi_fingers(arm)

    # ---- mesh attachments (camera mount + UMI fingers) ---------------------
    def _part_material(self, color):
        """Get/create a shared UsdPreviewSurface material (RTX needs a material).

        [KO] 부착 메시용 공유 UsdPreviewSurface 재질(없으면 생성). RTX 가 재질 없는 메시를 안 그림.
        """
        from pxr import UsdShade, UsdGeom, Sdf, Gf
        stage = ic.get_current_stage()
        UsdGeom.Scope.Define(stage, "/World/Looks")
        key = "_".join(str(int(c * 255)) for c in color)
        mpath = f"/World/Looks/part_{key}"
        if stage.GetPrimAtPath(mpath).IsValid():
            return UsdShade.Material.Get(stage, mpath)
        mat = UsdShade.Material.Define(stage, mpath)
        sh = UsdShade.Shader.Define(stage, mpath + "/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def _attach_mesh(self, link_path, child, mesh_usd, translate, rotate_xyz, color, scale=1.0):
        """Reference `mesh_usd` under a link prim with a local TRS + bound material,
        so it rigidly follows that link. Returns the prim path (or None).

        [KO] 링크 prim 아래에 메시 USD 를 로컬 TRS + 재질로 참조 -> 링크를 강체로 따라감.
        """
        from pxr import UsdGeom, Gf, UsdShade
        stage = ic.get_current_stage()
        parent = stage.GetPrimAtPath(link_path)
        if not parent or not parent.IsValid():
            print(f"[FR3] attach {child} skipped: no link {link_path}")
            return None
        if not os.path.exists(mesh_usd):
            print(f"[FR3] attach {child} skipped: missing mesh {mesh_usd}")
            return None
        path = f"{link_path}/{child}"
        prim = stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(mesh_usd)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in translate]))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*[float(v) for v in rotate_xyz]))
        if abs(scale - 1.0) > 1e-9:
            xf.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
        UsdShade.MaterialBindingAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(self._part_material(color))
        return path

    def _box(self, path, center, size, rot, color):
        """Draw a coloured box (UsdGeom.Cube scaled) at a local TRS under a link.

        [KO] 링크 아래에 색 있는 박스(UsdGeom.Cube 스케일) 하나 그림.
        """
        from pxr import UsdGeom, Gf, UsdShade
        stage = ic.get_current_stage()
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        prim = cube.GetPrim()
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*[float(v) for v in rot]))
        xf.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size]))
        UsdShade.MaterialBindingAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(self._part_material(color))
        return prim

    def _attach_camera_mount(self, arm: str):
        """Draw the OFFICIAL Franka 3D-printable camera mount (RealSenseD435 mount,
        doc R02241) holding an Intel RealSense D435i above the hand, looking down
        at the grasp. Modelled from the Franka guide figures (~65 mm tall, 50 mm
        wide); the exact STL lives on Franka World (login-gated).

        [KO] ★공식 Franka 3D 프린트 카메라 mount★(RealSenseD435 mount, 문서 R02241)을
             손 위에 그려 D435i 가 파지점을 내려다보게. Franka 가이드 도면(약 65x50mm)으로 모델링.
             실제 STL 은 Franka World(로그인 필요)에 있음 -> 받으면 교체 가능.
        """
        rcfg = self.cfg.get("robot", {})
        if not rcfg.get("attach_camera_mount", True):
            return
        from pxr import UsdGeom, Gf, UsdShade
        stage = ic.get_current_stage()
        hp = self.hand_path(arm)
        if not stage.GetPrimAtPath(hp).IsValid():
            return
        # OFFICIAL Franka mesh: RealSenseD435_Camera_Mount.STL (doc R02241), pink
        # (debug). Reference it under the hand with a tunable TRS; its local origin
        # is a corner (bbox ~48x60x50 mm), so mount_xyz/rpy position it on the hand.
        # [KO] ★공식 STL★(RealSenseD435_Camera_Mount, 핑크 디버그)을 손 아래에 참조. 로컬 원점이
        #      코너(bbox ~48x60x50mm)라 mount_xyz/rpy 로 손에 맞춰 배치.
        mesh = os.path.join(_ROOT, "assets", "franka_cam_mount", "realsense_d435_mount.usd")
        path = hp + "/cam_mount"
        prim = stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(mesh)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in rcfg.get("mount_xyz", [-0.024, -0.030, -0.025])]))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*[float(v) for v in rcfg.get("mount_rpy", [0.0, 0.0, 0.0])]))
        # D435i camera body (black) at the mount's camera position.
        body = rcfg.get("d435_xyz", [0.055, 0.0, 0.030])
        self._box(hp + "/d435i_body", center=body, size=[0.025, 0.090, 0.025],
                  rot=[0.0, 0.0, 0.0], color=[0.04, 0.04, 0.05])

    def _attach_umi_fingers(self, arm: str):
        """Mount the ORIGINAL UMI fin-ray finger on each FR3 finger (left as-is,
        right flipped 180 deg about Z so the grip faces oppose).

        [KO] ★원본 UMI★ fin-ray 손가락을 각 FR3 손가락에 부착(좌=그대로, 우=Z로 180도 뒤집어
             grip 면이 마주보게).
        """
        rcfg = self.cfg.get("robot", {})
        if not rcfg.get("attach_umi_fingers", True):
            return
        mesh = os.path.join(_ROOT, rcfg.get("umi_finger_mesh",
                                            "assets/umi_orig/finray_finger.usd"))
        t = rcfg.get("umi_finger_xyz", [0.0, 0.0, 0.015])
        rl = rcfg.get("umi_finger_rpy_left", [0.0, 0.0, 0.0])
        rr = rcfg.get("umi_finger_rpy_right", [0.0, 0.0, 180.0])
        s = float(rcfg.get("umi_finger_scale", 0.9))   # shrink the UMI gripper
        col = [0.05, 0.05, 0.06]
        pl = self._attach_mesh(f"{self.arm_path[arm]}/{self.fingers[0]}", "umi_finger",
                               mesh, t, rl, col, scale=s)
        pr = self._attach_mesh(f"{self.arm_path[arm]}/{self.fingers[1]}", "umi_finger",
                               mesh, t, rr, col, scale=s)
        # high-friction (sandpaper-like) grip surface on the fin-ray fingers.
        # [KO] fin-ray 손가락 표면에 사포 수준의 높은 마찰(physics material) 부여.
        for p in (pl, pr):
            if p:
                self._apply_grip_friction(p)

    def _grip_material(self):
        """Shared high-friction (sandpaper) physics material. [KO] 사포급 고마찰 물리재질(공유)."""
        from pxr import UsdShade, UsdGeom, UsdPhysics
        stage = ic.get_current_stage()
        mp = "/World/PhysicsMaterials/umi_grip"
        if stage.GetPrimAtPath(mp).IsValid():
            return UsdShade.Material.Get(stage, mp)
        UsdGeom.Scope.Define(stage, "/World/PhysicsMaterials")
        mat = UsdShade.Material.Define(stage, mp)
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        fr = self.cfg.get("robot", {}).get("umi_grip_friction", {})
        pm.CreateStaticFrictionAttr(float(fr.get("static", 1.1)))    # sandpaper ~1.0-1.2
        pm.CreateDynamicFrictionAttr(float(fr.get("dynamic", 1.0)))
        pm.CreateRestitutionAttr(0.0)
        return mat

    def _apply_grip_friction(self, prim_path):
        """Add convex collision + bind the high-friction material to a finray finger.

        [KO] finray 손가락에 볼록 충돌 + 고마찰 물리재질 바인딩(잡을 때 미끄러지지 않게).
        """
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
        stage = ic.get_current_stage()
        mat = self._grip_material()
        for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
            if p.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(p)
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr().Set("convexHull")
                UsdShade.MaterialBindingAPI.Apply(p)
                try:
                    UsdShade.MaterialBindingAPI(p).Bind(
                        mat, bindingStrength=UsdShade.Tokens.weakerThanDescendants,
                        materialPurpose="physics")
                except Exception as e:
                    print(f"[FR3] grip-friction bind failed: {e}")

    def _extend_gripper(self, arm: str):
        """Insert the FT sensor as a REAL gap: push the hand (and thus fingers,
        mount, camera) away from the flange (link8) by ft_offset along the approach
        axis, by offsetting the fr3_hand fixed joint. The yellow FT cylinder (a
        child of the hand at z[-ft_offset, 0]) then fills the gap.

        [KO] FT 센서를 ★실제 간격★으로 삽입: fr3_hand 고정조인트를 접근축으로 ft_offset 만큼
             밀어 손(+손가락/마운트/카메라)을 플랜지(link8)에서 떨어뜨림. 손에 붙은 노란 원기둥이
             그 간격을 채운다.
        """
        from pxr import Gf
        stage = ic.get_current_stage()
        jpath = f"{self.arm_path[arm]}/fr3_link8/fr3_hand_joint"
        joint = stage.GetPrimAtPath(jpath)
        if not joint or not joint.IsValid():
            print(f"[FR3] gripper-extend skipped ({arm}): no hand joint at {jpath}")
            return
        sign = float(self.cfg.get("robot", {}).get("ft_extend_sign", 1.0))
        for an in ("physics:localPos0", "physics:localPos1"):
            attr = joint.GetAttribute(an)
            if attr and attr.IsValid() and attr.Get() is not None:
                p = attr.Get()
                # +Z in the joint frame is the approach axis (toward the fingers)
                attr.Set(Gf.Vec3f(p[0], p[1], p[2] + sign * float(self.ft_offset)))
                print(f"[FR3] gripper extended ({arm}) {self.ft_offset} m via {an}")
                return
        print(f"[FR3] gripper-extend skipped ({arm}): no localPos attr on joint")

    def _attach_ft_sensor(self, arm: str):
        """Visual FT-sensor on the joint-7 ↔ gripper junction: a YELLOW cylinder
        (~ft_offset long) on the FLANGE/WRIST side (-Z), representing the force/
        torque sensor that lengthens the gripper. Purely visual (no collision),
        and on the -Z side so it does NOT occlude the down-looking wrist camera.

        [KO] 마지막 joint↔gripper 연결부의 FT 센서를 ★노란 원기둥★(길이≈ft_offset)으로 표시.
             플랜지/손목 쪽(-Z)에 둬서 아래를 보는 손목 카메라를 가리지 않게. 충돌 없음.
        """
        from pxr import UsdGeom, Gf, UsdPhysics, UsdShade
        stage = ic.get_current_stage()
        hp = self.hand_path(arm)
        hand_prim = stage.GetPrimAtPath(hp)
        if not hand_prim or not hand_prim.IsValid():
            print(f"[FR3] FT spacer skipped ({arm}): hand prim not found at {hp}")
            return
        path = hp + "/ft_sensor"
        cyl = UsdGeom.Cylinder.Define(stage, path)
        r, h = float(self.cfg.get("robot", {}).get("ft_radius", 0.040)), max(self.ft_offset, 1e-3)
        cyl.CreateRadiusAttr(r)
        cyl.CreateHeightAttr(h)
        cyl.CreateAxisAttr("Z")
        cyl.CreateExtentAttr([Gf.Vec3f(-r, -r, -h / 2.0), Gf.Vec3f(r, r, h / 2.0)])
        cyl.CreateDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.85, 0.0)])     # yellow
        xf = UsdGeom.Xformable(cyl.GetPrim())
        xf.ClearXformOpOrder()
        # -Z side: between the flange (z=0) and the wrist, so it does not block the cam.
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -h / 2.0))
        UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim())
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(self._part_material([1.0, 0.85, 0.0]))
        ca = UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        ca.CreateCollisionEnabledAttr(False)

    def _add_lights(self):
        try:
            from pxr import UsdLux, UsdGeom, Gf
            stage = ic.get_current_stage()
            dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
            dome.CreateIntensityAttr(1200.0)
            key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
            key.CreateIntensityAttr(3000.0)
            key.CreateAngleAttr(2.0)
            UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 10.0, 0.0))
            # second key from the other side so the table under the gripper is lit
            # (else it's in shadow and the wrist cam sees it black).
            key2 = UsdLux.DistantLight.Define(stage, "/World/KeyLight2")
            key2.CreateIntensityAttr(2000.0)
            key2.CreateAngleAttr(2.0)
            UsdGeom.Xformable(key2.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-30.0, -25.0, 0.0))
        except Exception as e:
            print(f"[FR3] light setup skipped: {e}")

    # ---- pose --------------------------------------------------------------
    def set_home_pose(self):
        """Send both arms to the home configuration and hold it (drive target).

        [KO] 두 팔을 home 자세로 보내고 그 자세를 유지(드라이브 목표=home). 흔들림 방지.
        """
        home = np.array(self.cfg.get("robot", {}).get(
            "home_q", [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]), dtype=np.float32)
        try:
            from isaacsim.core.utils.types import ArticulationAction
        except Exception:
            from omni.isaac.core.utils.types import ArticulationAction
        for arm in self.arms.values():
            if arm is None:
                continue
            try:
                n = arm.num_dof
                q = np.zeros(n, dtype=np.float32)
                k = min(n, home.shape[0])
                q[:k] = home[:k]
                # open the 2-finger gripper (DOF 7,8) so the UMI jaws are apart/visible.
                # [KO] 2지 그리퍼(DOF 7,8) 를 벌려 UMI jaw 가 떨어져 보이게.
                if n >= 9:
                    q[7] = q[8] = float(self.cfg.get("robot", {}).get("finger_open", 0.04))
                arm.set_joint_positions(q)
                arm.apply_action(ArticulationAction(joint_positions=q))
            except Exception:
                pass

    @property
    def info(self) -> dict:
        return {
            "table_top": self.table_top,
            "base_z": self.base_z,
            "object_prim_path": self.object_prim_path,
            "arm_paths": dict(self.arm_path),
            "hand_paths": {a: self.hand_path(a) for a in self.arm_path},
            "ft_sensor_offset": self.ft_offset,
        }
