"""
vlf.video_recorder
==================
Headless-friendly frame -> MP4 recorder. The server has no X server, so we never
open a GUI; instead we grab the offscreen-rendered camera frames and encode them
to `video/` ONLY when we want to visually verify a run.

Design: pipe raw RGB frames straight into the system `ffmpeg` over stdin
(rawvideo). This needs only numpy + the ffmpeg binary — no extra Python packages
inside Isaac's bundled interpreter (which may lack imageio/PIL).

[KO] 이 서버는 X server(디스플레이)가 없으므로 GUI 를 띄우지 않는다. 대신 카메라가
     오프스크린으로 렌더한 프레임을 모아 `video/` 폴더에 MP4 로 저장한다 ("확인이
     필요할 때만"). 인코딩은 시스템 ffmpeg 에 raw RGB 를 stdin 으로 흘려보내는 방식이라
     numpy 와 ffmpeg 바이너리만 있으면 되고, Isaac 번들 파이썬에 추가 패키지가 필요없다.
"""

from __future__ import annotations  # 지연 타입 평가

import os
import shutil       # ffmpeg 실행파일 탐색용
import subprocess   # ffmpeg 프로세스 실행/파이프용
from typing import Optional

import numpy as np  # 프레임 배열 처리


def _ffmpeg_bin() -> Optional[str]:
    """Locate ffmpeg (PATH first, then the common absolute path).

    [KO] ffmpeg 실행파일 위치 탐색: PATH 우선, 없으면 /usr/bin/ffmpeg 시도, 그래도 없으면 None.
    """
    return shutil.which("ffmpeg") or ("/usr/bin/ffmpeg"
                                      if os.path.exists("/usr/bin/ffmpeg") else None)


class VideoRecorder:
    """
    Accumulate frames and encode to an .mp4. Lazily starts ffmpeg once the first
    frame's resolution is known.

    [KO] 프레임을 받아 .mp4 로 인코딩. 첫 프레임에서 해상도를 알게 되면 그때 ffmpeg 시작.

    Usage:
        rec = VideoRecorder("video/smoke.mp4", fps=30)
        rec.add(rgb_uint8_HxWx3)   # every step you want in the video
        path = rec.close()         # finalize -> returns the mp4 path (or None)
    """

    def __init__(self, path: str, fps: int = 30, codec: str = "libx264"):
        self.path = path            # 출력 mp4 경로
        self.fps = int(fps)         # 초당 프레임 수
        self.codec = codec          # 비디오 코덱(기본 H.264)
        self.proc = None            # None=not started, False=no ffmpeg, else Popen  # 인코더 상태
        self.size = None            # (w, h)  # 첫 프레임으로 고정될 해상도
        self.n = 0                  # 기록한 프레임 수
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)  # 출력 폴더 보장

    def _start(self, w: int, h: int):
        # [KO] 첫 프레임 해상도(w,h)를 알게 된 시점에 ffmpeg 프로세스를 띄운다.
        binary = _ffmpeg_bin()
        if binary is None:
            print("[VideoRecorder] ffmpeg not found -> recording disabled.")  # ffmpeg 없으면 녹화 비활성
            self.proc = False
            return
        cmd = [
            binary, "-y", "-loglevel", "error",                 # 덮어쓰기 허용, 에러만 출력
            "-f", "rawvideo", "-pix_fmt", "rgb24",              # 입력: 가공 안 한 RGB24
            "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-",   # frames from stdin  # 크기/프레임율, 입력은 stdin("-")
            "-an", "-vcodec", self.codec, "-pix_fmt", "yuv420p", # 오디오 없음, 코덱/픽셀포맷(호환성 위해 yuv420p)
            self.path,                                          # 출력 파일
        ]
        try:
            # [KO] stdin 으로 프레임을 써넣을 수 있도록 PIPE 로 ffmpeg 실행
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.size = (w, h)      # 이후 모든 프레임은 이 크기에 맞춤
        except Exception as e:
            print(f"[VideoRecorder] failed to start ffmpeg: {e}")
            self.proc = False       # 실패 시 비활성 상태로

    def add(self, img: np.ndarray):
        """Append one frame (H, W, 3|4) uint8-ish. RGBA is reduced to RGB.

        [KO] 프레임 1장 추가. (H,W,3) 또는 (H,W,4) 허용하며 RGBA 는 RGB 로 줄인다.
        """
        img = np.asarray(img)
        if img.ndim != 3 or img.shape[2] < 3:
            return                  # 형식이 안 맞으면 무시
        if img.shape[2] == 4:
            img = img[..., :3]      # 알파 채널 제거
        img = np.ascontiguousarray(img.astype(np.uint8))  # uint8 연속 메모리로(바이트 출력 위해)
        h, w = img.shape[:2]
        if self.proc is None:
            self._start(w, h)       # 첫 프레임이면 ffmpeg 시작
        if not self.proc:            # False -> no ffmpeg  # ffmpeg 없으면 그냥 버림
            return
        if (w, h) != self.size:      # ffmpeg fixed to first size: crop/pad to match
            # [KO] ffmpeg 은 첫 해상도로 고정 -> 크기가 다르면 크롭/패딩으로 맞춘다
            ph, pw = self.size[1], self.size[0]
            fixed = np.zeros((ph, pw, 3), dtype=np.uint8)
            fixed[:min(h, ph), :min(w, pw)] = img[:min(h, ph), :min(w, pw)]
            img = fixed
        try:
            self.proc.stdin.write(img.tobytes())  # 원시 바이트를 ffmpeg stdin 으로 전송
            self.n += 1
        except Exception:
            pass  # 파이프가 닫혔을 수 있으니 조용히 무시

    def close(self) -> Optional[str]:
        """Finalize the video. Returns the path, or None if nothing was written.

        [KO] 녹화 종료: stdin 닫고 ffmpeg 마무리 대기. 기록 프레임 있으면 경로, 없으면 None.
        """
        if not self.proc:
            return None             # 시작 안 했거나 ffmpeg 없음
        try:
            self.proc.stdin.close()         # 입력 종료 신호
            self.proc.wait(timeout=120)     # 인코딩 마무리 대기
        except Exception:
            try:
                self.proc.kill()            # 멈추면 강제 종료
            except Exception:
                pass
        if self.n == 0:
            return None             # 프레임이 하나도 없었으면 결과 없음
        print(f"[VideoRecorder] wrote {self.n} frames -> {self.path}")
        return self.path


def save_image(img: np.ndarray, path: str):
    """
    Save a single frame to PNG via ffmpeg (no PIL needed).
    [KO] 단일 프레임을 ffmpeg 로 PNG 저장(PIL 불필요). 접촉 순간 스냅샷 등에 사용.
    """
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]          # RGBA -> RGB
    img = np.ascontiguousarray(img.astype(np.uint8))  # uint8 연속 메모리
    h, w = img.shape[:2]
    binary = _ffmpeg_bin()
    if binary is None:
        return None                 # ffmpeg 없으면 저장 불가
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)  # 폴더 보장
    # [KO] 한 프레임짜리 rawvideo 를 받아 PNG 1장으로 출력하는 ffmpeg 명령
    cmd = [binary, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-i", "-", "-frames:v", "1", path]
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.communicate(img.tobytes(), timeout=30)  # 바이트 전달 + 종료 대기
        return path
    except Exception:
        return None
