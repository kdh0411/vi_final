"""
train_qlora.py
------------------------------------------------------------
목적:
- Supervised Fine-Tuning(SFT)을 통해
  '짧은 요리 영상 프레임 시퀀스 + 텍스트 프롬프트'를 입력으로 받아
  '전체 요리 과정 요약'을 출력하도록 멀티모달 모델을 학습한다.

학습 전략:
- Qwen3-VL 기반 멀티모달 모델
- QLoRA(4bit) + LoRA를 사용하여
  전체 파라미터가 아닌 일부 파라미터만 미세조정 → GPU 메모리 절약

입력:
- dataset/data/train.jsonl
- dataset/data/val.jsonl
- CookingVideoDataset (dataset_module.py)

출력:
- weights/qlora_cooking/epoch_x/
  (학습된 LoRA adapter 가중치)
------------------------------------------------------------
"""

# ==============================
# 1. 필수 라이브러리 import
# ==============================
import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from dataset_module import CookingVideoDataset, default_collate_fn
from model_module import get_model_and_processor


# ==============================
# 2. 학습 하이퍼파라미터
# ==============================

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
# → 사용할 멀티모달 사전학습 모델

TRAIN_JSONL = "dataset/data/train.jsonl"
# → 학습 데이터(JSONL)

VAL_JSONL   = "dataset/data/val.jsonl"
# → 검증 데이터(JSONL)

OUTPUT_DIR = "weights/qlora_cooking"
# → LoRA adapter 가중치 저장 경로

EPOCHS = 3
# → 전체 데이터셋을 몇 번 반복 학습할지

LR = 2e-4
# → LoRA 학습에 적합한 learning rate

BATCH_SIZE = 1
# → 프레임 수가 유동적이므로 반드시 1
# → OOM 방지를 위한 핵심 설정

MAX_FRAMES = 16
# → Dataset에서 설정한 프레임 상한값과 동일

IMAGE_SIZE = 224
# → Dataset에서 resize한 이미지 크기와 동일

DEVICE = "cuda"
# → GPU 사용


# ==============================
# 3. Dataset / DataLoader 구성
# ==============================

# 학습용 Dataset 생성
train_dataset = CookingVideoDataset(
    jsonl_path=TRAIN_JSONL,   # train.jsonl 경로
    phase="train",            # 학습 모드
    max_frames=MAX_FRAMES,    # 프레임 최대 개수
    image_size=IMAGE_SIZE     # 이미지 크기
)

# 검증용 Dataset 생성
val_dataset = CookingVideoDataset(
    jsonl_path=VAL_JSONL,     # val.jsonl 경로
    phase="val",              # 검증 모드
    max_frames=MAX_FRAMES,
    image_size=IMAGE_SIZE
)

# 학습용 DataLoader
train_loader = DataLoader(
    train_dataset,            # Dataset 객체
    batch_size=BATCH_SIZE,    # batch size = 1
    shuffle=True,             # epoch마다 데이터 섞기
    collate_fn=default_collate_fn
    # → frames(list[PIL]) / prompt / label 그대로 유지
)

# 검증용 DataLoader
val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=default_collate_fn
)


# ==============================
# 4. Model / Processor 로드
# ==============================

# QLoRA + LoRA가 적용된 모델과 Processor를 동시에 로드
model, processor = get_model_and_processor(
    model_name=MODEL_NAME,        # 모델 이름
    device_map="auto",            # GPU/CPU 자동 배치
    offload_folder="offload",     # GPU 메모리 부족 시 offload
    use_gradient_checkpointing=True
    # → activation 저장 줄여서 메모리 절약
)

# 학습 모드로 전환
model.train()


# ==============================
# 5. Optimizer 설정
# ==============================

# LoRA 파라미터만 학습 대상으로 포함됨
optimizer = AdamW(
    model.parameters(),   # 학습 대상 파라미터
    lr=LR                 # learning rate
)


# ==============================
# 6. Training Loop
# ==============================

# 결과 저장 폴더 생성
os.makedirs(OUTPUT_DIR, exist_ok=True)

# epoch 반복
for epoch in range(EPOCHS):
    print(f"\n===== Epoch {epoch + 1}/{EPOCHS} =====")

    # epoch 전체 loss 누적
    total_loss = 0.0

    # batch 반복
    for step, batch in enumerate(tqdm(train_loader)):

        # batch 분해
        frames_batch, prompt_batch, label_batch, _ = batch

        # batch_size = 1 이므로 첫 번째 요소만 사용
        frames = frames_batch[0]   # list[PIL.Image]
        prompt = prompt_batch[0]   # 입력 프롬프트
        label  = label_batch[0]    # 정답 요약 텍스트

        # Qwen3-VL용 멀티모달 메시지 구성
        messages = [
            {
                "role": "user",
                "content": (
                    [{"type": "image"}] * len(frames)
                    + [{"type": "text", "text": prompt}]
                )
            }
        ]

        # Chat template 적용 (이미지 토큰 자동 삽입)
        full_prompt = processor.apply_chat_template(
            messages,
            add_generation_prompt=True
        )

        # Processor 호출
        inputs = processor(
            images=frames,
            text=full_prompt,
            return_tensors="pt"
        )

        # --------------------------------------------------
        # 정답 텍스트 토크나이즈
        # --------------------------------------------------
        answer_ids = processor.tokenizer(
            label,
            add_special_tokens=False,
            return_tensors="pt"
        ).input_ids

        # --------------------------------------------------
        # input 길이에 맞게 labels 생성
        # - 입력 토큰 부분은 -100으로 마스킹
        # - 정답 토큰 부분만 loss 계산
        # --------------------------------------------------
        input_ids = inputs["input_ids"]

        labels = torch.full_like(input_ids, -100)
        labels[:, -answer_ids.size(1):] = answer_ids

        # GPU로 이동
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        labels = labels.to(DEVICE)


        # --------------------------
        # Forward + Loss 계산
        # --------------------------
        outputs = model(
            **inputs,
            labels=labels           # SFT: 입력 → 정답 텍스트 예측
        )

        loss = outputs.loss        # cross-entropy loss

        # --------------------------
        # Backpropagation
        # --------------------------
        loss.backward()            # gradient 계산
        optimizer.step()           # 파라미터 업데이트
        optimizer.zero_grad()      # gradient 초기화

        # loss 누적
        total_loss += loss.item()

        # 중간 로그 출력
        if step % 10 == 0:
            print(f"[step {step}] loss: {loss.item():.4f}")

    # epoch 평균 loss 계산
    avg_loss = total_loss / len(train_loader)
    print(f"[Epoch {epoch+1}] avg loss: {avg_loss:.4f}")

    # epoch별 LoRA adapter 저장
    model.save_pretrained(
        os.path.join(OUTPUT_DIR, f"epoch_{epoch+1}")
    )


print("\n[OK] Training finished.")
