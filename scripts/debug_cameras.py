"""
scripts/debug_cameras.py
========================
Build the FR3 scene and save TWO debug plots:
  (1) video/debug_wrist_rgbd.png  — wrist Intel RealSense D435i: RGB + Depth
  (2) video/debug_scene_views.png — front + side + overview + top-down (table)

RUN: /PublicHDD2/ryugaeun/isaacsim-4.5/python.sh scripts/debug_cameras.py

[KO] FR3 장면을 만들고 디버그 플롯 2개 저장:
     (1) 손목 D435i RGB + Depth
     (2) front + side + overview + 위에서 수직으로 본 top-down(테이블) 뷰
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import yaml  # noqa: E402
from fr3.env import boot_simulation, FR3Env  # noqa: E402  (SimulationApp first)


def main():
    cfg = yaml.safe_load(open(os.path.join(_ROOT, "config", "scene.yaml")))
    sim_app = boot_simulation(headless=cfg.get("sim", {}).get("headless", True))
    sys.stdout.reconfigure(line_buffering=True)

    import numpy as np
    env = FR3Env(cfg)

    # RTX warm-up + keep the wrist cam pinned to the hand / aimed at the table.
    for _ in range(60):
        env.cam_wrist.update()
        env.world.step(render=True)

    obs = env.get_observation()
    over = np.asarray(obs.rgb_overview)
    front = np.asarray(obs.rgb_front)
    side = np.asarray(obs.rgb_side)
    top = np.asarray(obs.rgb_topdown)
    wri = np.asarray(obs.rgb_wrist)
    depth = np.asarray(obs.depth_wrist)
    dvalid = depth[depth > 0]
    print(f"[FR3] wrist RGB {wri.shape} | depth {depth.shape} "
          f"range=[{dvalid.min():.3f},{dvalid.max():.3f}]m hit={(depth>0).mean():.2f}")

    out_dir = os.path.join(_ROOT, "video")
    os.makedirs(out_dir, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- Plot 1: wrist D435i RGB + Depth --------------------------------------
    dm = np.ma.masked_where(depth <= 0, depth)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
    ax[0].imshow(wri); ax[0].set_title("Wrist D435i — RGB")
    im = ax[1].imshow(dm, cmap="turbo"); ax[1].set_title("Wrist D435i — Depth [m]")
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Wrist Intel RealSense D435i — RGB-D (calibrated)", fontsize=14)
    fig.tight_layout()
    p1 = os.path.join(out_dir, "debug_wrist_rgbd.png")
    fig.savefig(p1, dpi=120)

    # --- Plot 2: front / side / overview / top-down ---------------------------
    fig2, ax2 = plt.subplots(2, 2, figsize=(12, 9))
    ax2[0, 0].imshow(front); ax2[0, 0].set_title("Front")
    ax2[0, 1].imshow(side);  ax2[0, 1].set_title("Side")
    ax2[1, 0].imshow(over);  ax2[1, 0].set_title("Overview (45° oblique)")
    ax2[1, 1].imshow(top);   ax2[1, 1].set_title("Top-down (vertical, table)")
    for a in ax2.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig2.suptitle("FR3 bimanual — scene views", fontsize=14)
    fig2.tight_layout()
    p2 = os.path.join(out_dir, "debug_scene_views.png")
    fig2.savefig(p2, dpi=120)

    print(f"[FR3] saved -> {p1}")
    print(f"[FR3] saved -> {p2}")

    sys.stdout.flush()
    sim_app.close()


if __name__ == "__main__":
    main()
