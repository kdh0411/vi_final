"""
dataset_module.py
------------------------------------------------------------
목적:
- 요리 1개 = 여러 step을 합친 프레임 시퀀스(각 step당 1프레임)
  구조로 만들어진 JSONL(train/val/test)을 읽어
  PyTorch Dataset 형태로 제공한다.

데이터 구조(한 샘플):
{
  "id": "train_0001",
  "frames_dir": "dataset/frames/yc_0001",
  "prompt": "...",
  "label": "..."
}

설계 핵심:
- frames_dir 안의 jpg들을 "시간 순서"로 정렬하여 리스트로 읽는다.
- 프레임이 없거나 디렉토리가 비어있으면 안전하게 스킵할 수 있도록 방어한다.
- 모델 전처리(토크나이즈/이미지 전처리)는 보통 collate_fn에서 Processor로 처리하므로,
  Dataset은 PIL Image 리스트 + 텍스트(prompt/label)를 반환하는 역할에 집중한다.
------------------------------------------------------------
"""

import os
import os.path as osp
import json
from PIL import Image

import numpy as np
import torch
import torch.utils.data as data


# ------------------------------------------------------------
# 1) JSONL 파일을 읽어서 샘플 리스트를 만드는 함수
# ------------------------------------------------------------
def load_jsonl(jsonl_path):
    """
    JSONL 파일을 읽어서 list[dict]로 반환한다.

    Parameters
    ----------
    jsonl_path : str
        train.jsonl / val.jsonl / test.jsonl 경로

    Returns
    -------
    samples : list
        각 줄(JSON)을 dict로 파싱한 리스트
    """
    # 샘플 리스트 초기화
    samples = []

    # 파일 열기
    with open(jsonl_path, "r", encoding="utf-8") as f:
        # 한 줄씩 읽기
        for line in f:
            # 공백 라인 방어
            line = line.strip()
            if len(line) == 0:
                continue

            # JSON 파싱
            item = json.loads(line)

            # 리스트에 추가
            samples.append(item)

    return samples


# ------------------------------------------------------------
# 2) frames_dir 안에서 프레임 파일 리스트를 만드는 함수
# ------------------------------------------------------------
def make_framepath_list(frames_dir, exts=(".jpg", ".jpeg", ".png")):
    """
    frames_dir 아래의 이미지 파일 경로 리스트를 시간 순서대로 생성한다.

    파일명 예:
    00_s00.jpg
    01_s01.jpg
    ...

    Parameters
    ----------
    frames_dir : str
        프레임 폴더 경로
    exts : tuple
        허용 확장자

    Returns
    -------
    frame_list : list
        정렬된 프레임 파일 경로 리스트
    """
    # frames_dir이 없으면 빈 리스트 반환
    if not osp.isdir(frames_dir):
        return []

    # 폴더 안 파일 목록 읽기
    files = os.listdir(frames_dir)

    # 이미지 파일만 필터링
    img_files = []
    for fn in files:
        # 확장자 체크
        if fn.lower().endswith(exts):
            img_files.append(fn)

    # 파일명 기준 정렬 (00_, 01_ ... 순서 유지)
    img_files = sorted(img_files)

    # 전체 경로로 변환
    frame_list = []
    for fn in img_files:
        frame_list.append(osp.join(frames_dir, fn))

    return frame_list


# ------------------------------------------------------------
# 3) 프레임 개수가 많을 때 상한을 두는 샘플링 함수
# ------------------------------------------------------------
def sample_frame_list(frame_list, max_frames=16):
    """
    프레임 리스트가 너무 길면 max_frames로 줄인다.
    시간 흐름을 유지하기 위해 균등 간격 샘플링을 사용한다.

    Parameters
    ----------
    frame_list : list
        전체 프레임 경로 리스트
    max_frames : int
        최대 사용할 프레임 수

    Returns
    -------
    sampled : list
        샘플링된 프레임 경로 리스트
    """
    # 프레임이 max_frames 이하면 그대로 반환
    if len(frame_list) <= max_frames:
        return frame_list

    # 균등 간격 인덱스 생성
    idxs = np.linspace(0, len(frame_list) - 1, max_frames).astype(int)

    # 샘플링 리스트 생성
    sampled = []
    for i in idxs:
        sampled.append(frame_list[i])

    return sampled


# ------------------------------------------------------------
# 4) 요리 영상 Dataset 클래스
# ------------------------------------------------------------
class CookingVideoDataset(data.Dataset):
    """
    요리 영상(프레임 시퀀스) + 텍스트(prompt/label)을 제공하는 Dataset

    Attributes
    ----------
    samples : list
        JSONL에서 읽어온 샘플(dict) 리스트
    phase : str
        "train" / "val" / "test"
    max_frames : int
        프레임 최대 개수 (OOM 방지용)
    """

    def __init__(self, jsonl_path, phase="train", max_frames=16, image_size=224):
        # JSONL 경로 저장
        self.jsonl_path = jsonl_path

        # phase 저장
        self.phase = phase

        # 최대 프레임 수 저장
        self.max_frames = max_frames

        # 프레임 이미지 크기
        self.image_size = image_size

        # JSONL 로드
        raw_samples = load_jsonl(jsonl_path)

        # 유효 샘플만 필터링
        self.samples = []

        # 각 샘플 검사
        for item in raw_samples:
            # frames_dir 읽기
            frames_dir = item.get("frames_dir", None)

            # frames_dir이 없으면 스킵
            if frames_dir is None:
                continue

            # 프레임 리스트 만들기
            frame_list = make_framepath_list(frames_dir)

            # 프레임이 1장도 없으면 스킵
            if len(frame_list) == 0:
                continue

            # 정상 샘플만 추가
            self.samples.append(item)

    def __len__(self):
        """데이터 개수 반환"""
        return len(self.samples)

    def __getitem__(self, index):
        """
        index번째 샘플을 꺼내어 반환
        """
        # pull_item으로 실제 데이터 구성
        frames, prompt, label, sample_id = self.pull_item(index)

        # 학습용 반환 형태 (필요하면 dict로 통일)
        return frames, prompt, label, sample_id

    def pull_item(self, index):
        """
        frames(PIL Image list), prompt(str), label(str), id(str)을 반환한다.
        """
        # 샘플 dict
        item = self.samples[index]

        # 샘플 id
        sample_id = item.get("id", f"{self.phase}_{index:04d}")

        # frames_dir 경로
        frames_dir = item["frames_dir"]

        # 프레임 파일 리스트 생성
        frame_list = make_framepath_list(frames_dir)

        # 프레임 수 제한(균등 샘플링)
        frame_list = sample_frame_list(frame_list, max_frames=self.max_frames)

        # 프레임 이미지 로드(PIL) + resize
        frames = []
        for fp in frame_list:
            # 이미지 열기
            img = Image.open(fp).convert("RGB")

            # 해상도 축소 (OOM 방지)
            img = img.resize(
                (self.image_size, self.image_size),
                resample=Image.BILINEAR
            )

            # 리스트에 추가
            frames.append(img)

        # prompt 텍스트
        prompt = item.get("prompt", "")

        # label 텍스트
        label = item.get("label", "")

        return frames, prompt, label, sample_id



# ------------------------------------------------------------
# 5) DataLoader에서 쓰기 좋은 collate_fn
# ------------------------------------------------------------
def default_collate_fn(batch):
    """
    batch를 리스트 형태로 모아서 반환한다.
    (Processor를 사용하는 경우, collate 단계에서 Processor로 변환하는 편이 일반적)

    Returns
    -------
    frames_batch : list[list[PIL.Image]]
    prompt_batch : list[str]
    label_batch  : list[str]
    id_batch     : list[str]
    """
    # 배치 분해
    frames_batch = []
    prompt_batch = []
    label_batch = []
    id_batch = []

    # 샘플 반복
    for frames, prompt, label, sample_id in batch:
        frames_batch.append(frames)
        prompt_batch.append(prompt)
        label_batch.append(label)
        id_batch.append(sample_id)

    return frames_batch, prompt_batch, label_batch, id_batch


# ------------------------------------------------------------
# 6) 간단 동작 확인
# ------------------------------------------------------------
if __name__ == "__main__":
    # 예시 JSONL 경로
    train_jsonl = "dataset/data/train.jsonl"

    # Dataset 생성
    train_dataset = CookingVideoDataset(
        jsonl_path=train_jsonl,
        phase="train",
        max_frames=16
    )

    # 길이 확인
    print("[INFO] train_dataset length:", len(train_dataset))

    # 하나 꺼내보기
    frames, prompt, label, sample_id = train_dataset.__getitem__(1)

    # 출력 확인
    print("[INFO] sample_id:", sample_id)
    print("[INFO] num_frames:", len(frames))
    print("[INFO] prompt head:", prompt[:80])
    print("[INFO] label head:", label[:80])

    # DataLoader 예시
    loader = data.DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=default_collate_fn
    )

    # 배치 확인
    frames_b, prompt_b, label_b, id_b = next(iter(loader))
    print("[INFO] batch num:", len(frames_b), len(prompt_b), len(label_b), len(id_b))
