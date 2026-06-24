"""
fr3 — bimanual FR3 Isaac Sim environment with a pluggable model interface.

Ported from the VLF project (/PublicSSD/ryugaeun/VLF) and reshaped around a
clean `BaseModel` interface so different policies/VLMs can drive the same scene.

[KO] VLF 시뮬 환경을 가져와(port) "모델을 쉽게 갈아끼우는 인터페이스" 중심으로 재구성한 패키지.
     - scene.py            : 양팔 FR3 + 테이블 + 물체 (새 배치: 같은 정면, base 간격 0.91m 등)
     - cameras.py          : 디버그용 top-down 카메라 + gripper(손목) 카메라
     - env.py              : 관측(obs)/행동(action) 루프 = FR3Env
     - model_interface.py  : BaseModel(reset/act) + 레지스트리 + 스텁 정책들
     - isaac_compat.py     : Isaac 버전 호환 심볼 해석기 (VLF 에서 복사)
     - video_recorder.py   : 헤드리스 프레임 -> mp4/png (VLF 에서 복사)
"""
