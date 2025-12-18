"""
1_sample_youcook2_videos.py
------------------------------------------------------------
목적:
- Hugging Face의 lmms-lab/YouCook2 데이터셋에서
  '요리 1개(= youtube_id 1개)'를 단위로 샘플링하여
- 이후 다운로드/프레임추출/학습용 JSONL 생성에서
  이 메타데이터를 입력으로 사용한다.

왜 필요한가?
- YouCook2는 row(=step segment) 단위로 [start, end] 구간(segment)과
  그 구간 설명(sentence)을 제공한다.
- 우리가 원하는 건 "쇼츠 영상 → 전체 요리 과정 요약"이므로,
  step 하나가 아니라 같은 youtube_id에 속한 step들을
  시간순으로 묶어서 '전체 흐름' 샘플을 만들어야 한다.

출력:
- 프로젝트 루트(또는 tools/)에 youcook2_videos.json 생성
  (이 파일이 다음 단계(download) 스크립트의 입력이 됨)

메타데이터 구조(샘플 1개):
{
  "youtube_id": "...",
  "video_url": "...",
  "recipe_type": ...,
  "steps": [
    {
      "segment": [start, end],
      "sentence": "..."
    },
    ...
  ]
}

------------------------------------------------------------
"""

import json
import random
from collections import defaultdict
from datasets import load_dataset

# -------------------------
# 샘플링 설정값
# -------------------------
NUM_SAMPLES = 120     # 최종 사용할 "요리(video)" 개수
MIN_STEPS = 3         # 너무 step이 적으면 '과정'이 안 보임
MAX_STEPS = 10         # 너무 step이 많으면 길어져서 쇼츠 느낌이 약함
MIN_TOTAL_LEN = 15    # 전체 step 합(초) 최소
MAX_TOTAL_LEN = 120    # 전체 step 합(초) 최대 (쇼츠 목표)
SEED = 42             # 재현성 보장용 랜덤 시드

random.seed(SEED)


def load_youcook2_pool():
    """
    전체 후보 pool 로드 함수

    - lmms-lab/YouCook2는 split이 val/test만 제공되는 경우가 있어
      val + test를 합쳐 전체 후보 pool로 사용한다.
    - 반환: list[dict] (row=step)
    """
    # val split 로드
    ds_val = load_dataset("lmms-lab/YouCook2", split="val")
    # test split 로드
    ds_test = load_dataset("lmms-lab/YouCook2", split="test")
    # Dataset -> list 변환 (다루기 편함)
    return list(ds_val) + list(ds_test)


def group_by_youtube_id(items):
    """
    주요 함수: step(row)들을 youtube_id 기준으로 묶는다.

    - 입력: items (row=step) list
    - 출력: dict[youtube_id] = list[step_row]
    """
    # youtube_id -> step list
    groups = defaultdict(list)

    # row를 하나씩 확인
    for it in items:
        # youtube_id 꺼내기
        vid = it["youtube_id"]
        # 해당 vid 그룹에 step 추가
        groups[vid].append(it)

    # 각 vid에 대해 시간순(시작시간)으로 정렬
    for vid in groups:
        # segment[0] = start
        groups[vid].sort(key=lambda x: float(x["segment"][0]))

    return groups


def total_length_seconds(step_rows):
    """
    여러 step의 전체 길이(초)를 계산하는 함수

    - 각 step의 (end-start)를 합산
    """
    total = 0.0
    for r in step_rows:
        start, end = r["segment"]
        total += float(end) - float(start)
    return total


def build_video_samples(groups):
    """
    주요 함수: youtube_id 그룹을 '요리 단위 샘플'로 변환한다.

    - 필터 조건:
      (1) step 개수: MIN_STEPS ~ MAX_STEPS
      (2) 전체 길이(초): MIN_TOTAL_LEN ~ MAX_TOTAL_LEN
    - 반환: list[dict] (샘플 1개 = 요리 1개)
    """
    video_samples = []

    # 모든 youtube_id에 대해 반복
    for vid, rows in groups.items():
        # step 개수
        num_steps = len(rows)

        # step 개수 조건 확인
        if num_steps < MIN_STEPS or num_steps > MAX_STEPS:
            continue

        # 전체 길이(초) 계산
        total_len = total_length_seconds(rows)

        # 전체 길이 조건 확인
        if total_len < MIN_TOTAL_LEN or total_len > MAX_TOTAL_LEN:
            continue

        # video_url (있으면 사용, 없으면 youtube_id로 구성)
        video_url = rows[0].get("video_url")
        if not video_url:
            video_url = f"https://www.youtube.com/watch?v={vid}"

        # recipe_type (있으면 사용)
        recipe_type = rows[0].get("recipe_type", None)

        # steps 구조로 변환 (필요한 필드만)
        steps = []
        for r in rows:
            steps.append({
                "segment": r["segment"],       # [start, end]
                "sentence": r["sentence"],     # step 설명
            })

        # 최종 샘플 dict 구성
        sample = {
            "youtube_id": vid,
            "video_url": video_url,
            "recipe_type": recipe_type,
            "num_steps": num_steps,
            "total_len": total_len,
            "steps": steps
        }

        # 후보에 추가
        video_samples.append(sample)

    return video_samples


def main():
    # 1) 전체 후보 pool 로드 (row=step)
    pool = load_youcook2_pool()
    print(f"[INFO] Total step-rows in pool: {len(pool)}")

    # 2) youtube_id 기준으로 그룹화
    groups = group_by_youtube_id(pool)
    print(f"[INFO] Total unique videos (youtube_id): {len(groups)}")

    # 3) 그룹을 요리 단위 샘플로 변환 + 필터링
    candidates = build_video_samples(groups)
    print(f"[INFO] Filtered video candidates: {len(candidates)}")
    print(f"[INFO] Condition: steps={MIN_STEPS}~{MAX_STEPS}, total_len={MIN_TOTAL_LEN}~{MAX_TOTAL_LEN}s")

    # candidates가 NUM_SAMPLES보다 적으면 샘플링 불가하니 방어
    if len(candidates) < NUM_SAMPLES:
        raise ValueError(
            f"Not enough video candidates to sample {NUM_SAMPLES}. "
            f"Got only {len(candidates)} after filtering."
        )

    # 4) 요리(video) 단위 랜덤 샘플링 (SEED 고정)
    samples = random.sample(candidates, NUM_SAMPLES)

    # 5) 저장: 다음 단계(download)에서 youtube_id/steps(segments)을 사용함
    out_path = "youcook2_videos.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved → {out_path}")
    print("[INFO] Next: update download script to read youcook2_videos_300.json")


if __name__ == "__main__":
    main()
