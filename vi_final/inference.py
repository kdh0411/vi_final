"""
inference.py
------------------------------------------------------------
목적:
- 학습된 QLoRA adapter를 사용하여
  단일 요리 쇼츠 영상(mp4)을 입력으로 받아
  전체 요리 과정 요약을 생성하고 output.txt로 저장한다.
------------------------------------------------------------
"""

# ==============================
# 1. 라이브러리 import
# ==============================
import os
import cv2
import torch
import numpy as np
from PIL import Image

from peft import PeftModel
from model_module import get_model_and_processor


# ==============================
# 2. 설정값
# ==============================
VIDEO_PATH = "test/test_video.mp4"
LORA_PATH = "weights/qlora_cooking/epoch_3"
OUTPUT_TXT = "output.txt"

MAX_FRAMES = 16
IMAGE_SIZE = 224
DEVICE = "cuda"


# ==============================
# 3. 영상 → 프레임 추출
# ==============================
def extract_frames_from_video(video_path, max_frames=16):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    idxs = np.linspace(0, total_frames - 1, max_frames).astype(int)
    frames = []

    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        frames.append(img)

    cap.release()
    return frames


# ==============================
# 4. Inference 메인
# ==============================
def main():
    # --------------------------
    # base model + processor 로드
    # --------------------------
    model, processor = get_model_and_processor(
        model_name="Qwen/Qwen3-VL-8B-Instruct",
        device_map="auto",
        use_gradient_checkpointing=False  # inference에서는 필요 없음
    )

    # --------------------------
    # 학습된 LoRA adapter 로드
    # --------------------------
    model = PeftModel.from_pretrained(
        model,
        LORA_PATH
    )

    model.eval()

    # --------------------------
    # 프레임 추출
    # --------------------------
    frames = extract_frames_from_video(VIDEO_PATH, MAX_FRAMES)

    print(f"[INFO] extracted frames: {len(frames)}")

    # --------------------------
    # Qwen3-VL 메시지 구성
    # --------------------------
    messages = [
        {
            "role": "user",
            "content": (
                [{"type": "image"}] * len(frames)
                + [{
                    "type": "text",
                    "text": (
                        "You are a cooking assistant.\n"
                        "The following frames are extracted from a short cooking video.\n"
                        "The frames are ordered chronologically.\n"
                        "Summarize the FULL cooking process step by step."
                    )
                }]
            )
        }
    ]

    # chat template 적용
    prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True
    )

    # --------------------------
    # Processor 입력
    # --------------------------
    inputs = processor(
        images=frames,
        text=prompt,
        return_tensors="pt"
    )

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    # --------------------------
    # Generation
    # --------------------------
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False
        )

    result = processor.tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    # --------------------------
    # output.txt 저장
    # --------------------------
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write(result)

    print("\n[OK] Inference finished.")
    print(f"[OK] Result saved to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
