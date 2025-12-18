"""
4_build_jsonl.py
------------------------------------------------------------
목적:
- 요리 단위로 정리된 프레임 디렉토리와
  전체 요리 과정 요약 정답(label)을 묶어
  학습용 JSONL(train/val/test)을 생성한다.

설계 핵심:
- 요리 1개 = JSONL 1 sample
- 프레임이 없는 yc_xxxx 디렉토리는 자동 제외
- 모델이 '전체 조리 과정 요약'을 학습하도록 구성
------------------------------------------------------------
"""

import json
import os
import random

# -------------------------
# 경로 설정
# -------------------------
VIDEO_JSON = "tools/youcook2_videos.json"   # 요리 단위 메타데이터
FRAME_DIR = "dataset/frames"                # 프레임 디렉토리
OUT_DIR = "dataset/data"                    # JSONL 출력 경로

os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
# 데이터 로드
# -------------------------
with open(VIDEO_JSON, "r", encoding="utf-8") as f:
    videos = json.load(f)

# 재현성 확보
random.seed(42)
random.shuffle(videos)

# 프레임이 실제로 존재하는 video만 필터링
valid_videos = []

for idx, video in enumerate(videos):
    video_id = f"yc_{idx:04d}"
    frame_path = os.path.join(FRAME_DIR, video_id)

    # 프레임 디렉토리 존재 + jpg 1장 이상 있는 경우만 사용
    if os.path.isdir(frame_path) and any(
        f.endswith(".jpg") for f in os.listdir(frame_path)
    ):
        valid_videos.append((video_id, video))
    else:
        print(f"[SKIP] {video_id} (no frames)")

print(f"[INFO] Valid videos for dataset: {len(valid_videos)}")

# train / val / test 분할
num_total = len(valid_videos)
num_train = int(num_total * 0.8)
num_val = int(num_total * 0.9)

splits = {
    "train": valid_videos[:num_train],
    "val": valid_videos[num_train:num_val],
    "test": valid_videos[num_val:]
}

# 전체 요리 과정 요약용 프롬프트
PROMPT = (
    "You are a cooking assistant.\n"
    "The following frames are extracted from a short cooking video.\n"
    "The frames are ordered chronologically from left to right, top to bottom.\n\n"
    "Summarize the FULL cooking process shown in the video.\n\n"
    "Output format:\n"
    "[Ingredients]\n"
    "- ...\n\n"
    "[Steps]\n"
    "1) ...\n"
    "2) ...\n\n"
    "[Final Result]\n"
    "- ..."
)


def build_label(video):
    """
    주요 함수:
    - YouCook2 step sentence들을 이용해
      전체 요리 과정 요약 정답(label)을 구성한다.
    """
    lines = []

    # Steps 섹션
    lines.append("[Steps]")
    for i, step in enumerate(video["steps"], 1):
        lines.append(f"{i}) {step['sentence']}")

    # Final Result (간단 요약)
    lines.append("\n[Final Result]")
    lines.append(
        "This video demonstrates the complete cooking process "
        "from preparation to final assembly of the dish."
    )

    return "\n".join(lines)


def main():
    # split별 JSONL 생성
    for split, items in splits.items():
        out_path = os.path.join(OUT_DIR, f"{split}.jsonl")

        with open(out_path, "w", encoding="utf-8") as f:
            for idx, (video_id, video) in enumerate(items):
                sample = {
                    "id": f"{split}_{idx:04d}",
                    "frames_dir": os.path.join(FRAME_DIR, video_id),
                    "prompt": PROMPT,
                    "label": build_label(video)
                }

                # JSONL 한 줄씩 기록
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

        print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
