"""
2_download_segments.py
------------------------------------------------------------
목적:
- 1_sample_youcook2_videos.py에서 생성한
  youcook2_videos.json을 읽어
- 각 요리(video) 아래에 포함된 step(segment)들을
  개별 mp4 파일로 다운로드한다.

왜 step별로 나누나?
- 이후 프레임 추출 시
  step별 대표 프레임을 뽑아
  전체 요리 흐름을 구성하기 위함

출력 구조:
dataset/videos/
 ├── yc_0000/
 │    ├── s00.mp4
 │    ├── s01.mp4
 │    └── ...
 ├── yc_0001/
 │    ├── s00.mp4
 │    └── ...
------------------------------------------------------------
"""

import json
import os
import subprocess

# -------------------------
# 경로 설정
# -------------------------
VIDEO_JSON = "tools/youcook2_videos.json"  # 요리 단위 메타데이터
OUT_DIR = "dataset/videos"

os.makedirs(OUT_DIR, exist_ok=True)


def download_step(video_idx, step_idx, youtube_id, segment):
    """
    단일 step(segment)를 mp4로 다운로드하는 함수

    - video_idx : 요리 인덱스 (yc_XXXX)
    - step_idx  : step 인덱스 (s00, s01, ...)
    - segment   : [start, end] (초)
    """
    # 요리별 디렉토리
    video_dir = os.path.join(OUT_DIR, f"yc_{video_idx:04d}")
    os.makedirs(video_dir, exist_ok=True)

    # 출력 파일명
    out_path = os.path.join(video_dir, f"s{step_idx:02d}.mp4")

    # 이미 있으면 스킵
    if os.path.exists(out_path):
        print(f"[SKIP] {out_path}")
        return

    start, end = segment
    url = f"https://www.youtube.com/watch?v={youtube_id}"

    # yt-dlp 명령어 (구간 다운로드)
    cmd = [
        "yt-dlp",
        "-f", "mp4",
        "--download-sections", f"*{start}-{end}",
        url,
        "-o", out_path
    ]

    print("[CMD]", " ".join(cmd))
    subprocess.run(cmd)


def main():
    # 요리 단위 메타데이터 로드
    with open(VIDEO_JSON, "r", encoding="utf-8") as f:
        videos = json.load(f)

    print(f"[INFO] Total videos to download: {len(videos)}")

    # 각 요리에 대해 반복
    for vid_idx, video in enumerate(videos):
        youtube_id = video["youtube_id"]
        steps = video["steps"]

        # step별 다운로드
        for step_idx, step in enumerate(steps):
            download_step(
                video_idx=vid_idx,
                step_idx=step_idx,
                youtube_id=youtube_id,
                segment=step["segment"]
            )

    print("[INFO] Download finished.")


if __name__ == "__main__":
    main()
