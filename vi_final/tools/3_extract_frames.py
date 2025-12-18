"""
3_extract_frames.py
------------------------------------------------------------
목적:
- step별로 다운로드된 mp4 파일에서
  '대표 프레임 1장'을 추출한다.
- 각 step은 5~10초 내외로 비교적 짧기 때문에,
  중앙 프레임 1장으로 해당 조리 단계를 대표한다.

설계 핵심:
- step당 프레임 1장 (중앙 프레임)
- 파일명에 시간 순서 인덱스를 포함하여
  전체 요리 과정의 시간 흐름을 유지한다.
- mp4가 없는 yc_xxxx 디렉토리는 자동으로 스킵한다.

출력 구조:
dataset/frames/
 ├── yc_0000/
 │    ├── 00_s00.jpg
 │    ├── 01_s01.jpg
 │    ├── 02_s02.jpg
 │    └── ...
------------------------------------------------------------
"""

import os
import cv2

# -------------------------
# 경로 설정
# -------------------------
VIDEO_DIR = "dataset/videos"   # step mp4 경로
FRAME_DIR = "dataset/frames"   # 프레임 저장 경로

# 프레임 저장 디렉토리 생성
os.makedirs(FRAME_DIR, exist_ok=True)


def extract_middle_frame(video_path, out_path):
    """
    주요 함수:
    - 단일 step mp4에서 중앙 프레임 1장을 추출한다.
    """
    # 비디오 열기
    cap = cv2.VideoCapture(video_path)

    # 전체 프레임 수
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 비정상 영상 방어
    if total_frames <= 0:
        cap.release()
        return False

    # 중앙 프레임 인덱스
    target_idx = total_frames // 2

    current_idx = 0
    saved = False

    # 프레임 순차 읽기
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 중앙 프레임 저장
        if current_idx == target_idx:
            cv2.imwrite(out_path, frame)
            saved = True
            break

        current_idx += 1

    cap.release()
    return saved


def main():
    # 요리(video) 디렉토리 단위 반복
    for video_dir in sorted(os.listdir(VIDEO_DIR)):
        video_path = os.path.join(VIDEO_DIR, video_dir)

        # 디렉토리만 처리
        if not os.path.isdir(video_path):
            continue

        # mp4 파일 목록 확인
        step_files = sorted(
            [f for f in os.listdir(video_path) if f.endswith(".mp4")]
        )

        # mp4가 하나도 없으면 스킵
        if len(step_files) == 0:
            print(f"[SKIP] {video_dir} (no mp4 files)")
            continue

        # 프레임 출력 디렉토리
        out_dir = os.path.join(FRAME_DIR, video_dir)
        os.makedirs(out_dir, exist_ok=True)

        frame_counter = 0  # 시간 순서 인덱스

        # step mp4 반복
        for step_file in step_files:
            # step 이름 (s00, s01, ...)
            step_name = step_file.replace(".mp4", "")

            # 입력 mp4 경로
            in_path = os.path.join(video_path, step_file)

            # 출력 프레임 경로
            out_path = os.path.join(
                out_dir, f"{frame_counter:02d}_{step_name}.jpg"
            )

            # 이미 존재하면 스킵
            if os.path.exists(out_path):
                frame_counter += 1
                continue

            # 중앙 프레임 추출
            ok = extract_middle_frame(in_path, out_path)

            if ok:
                print(f"[OK] {video_dir}/{step_name}")
                frame_counter += 1
            else:
                print(f"[FAIL] {video_dir}/{step_name}")


if __name__ == "__main__":
    main()
