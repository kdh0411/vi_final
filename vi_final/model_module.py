"""
model_module.py
------------------------------------------------------------
목적:
- Qwen3-VL 계열 멀티모달 모델을
  QLoRA(4bit) + LoRA 방식으로 학습 가능하게 로드한다.

역할:
- Dataset에서 전달되는
  frames(list[PIL.Image]) + prompt(str)
  를 train_qlora.py에서 Processor로 처리할 수 있도록
  (model, processor)를 한 번에 구성해 반환한다.

설계 원칙:
- 이미지 resize는 Dataset에서 이미 224x224로 수행 → Processor에서는 size 지정 X
- 16GB GPU 환경에서 학습 가능하도록 4bit QLoRA 사용
- LoRA는 attention projection(q/k/v/o)에만 적용
------------------------------------------------------------
"""

# ==============================
# 1. 필수 라이브러리 import
# ==============================

import os
import torch
# Hugging Face Transformers 관련 import
from transformers import (
    AutoProcessor,                   # 멀티모달 processor (image + text)
    AutoModelForImageTextToText,     # 이미지+텍스트 → 텍스트 생성 모델
    BitsAndBytesConfig               # 4bit QLoRA 설정용 클래스
)
# PEFT (Parameter-Efficient Fine-Tuning) 관련 import
from peft import (
    LoraConfig,                      # LoRA 설정 클래스
    get_peft_model,                  # base model에 LoRA 적용
    prepare_model_for_kbit_training  # k-bit 학습 안정화 처리
)


# ==============================
# 2. Processor 로드 함수
# ==============================
def build_processor(model_name):
    """
    멀티모달 Processor를 로드한다.

    주의:
    - Dataset 단계에서 이미 이미지 resize(224x224)를 수행했으므로
      여기서는 size를 강제하지 않는다.
    - 중복 resize를 막아 vision token 폭증(OOM)을 방지한다.
    """

    # Hugging Face Hub 또는 로컬에서 Processor 로드
    processor = AutoProcessor.from_pretrained(
        model_name,          # 모델 이름 또는 경로
        trust_remote_code=True
        # 
    )

    # Processor 반환
    return processor


# ==============================
# 3. QLoRA 4bit 설정 함수
# ==============================
def build_quant_config():
    """
    bitsandbytes 기반 4bit QLoRA 설정을 생성한다.

    설정 이유:
    - load_in_4bit: GPU 메모리 사용량 대폭 감소
    - nf4: 분포 기반 양자화 → 성능 유지
    - double quant: 추가 압축
    - float16 compute: 안정성과 성능 균형
    """

    # 4bit 양자화 설정 객체 생성
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,                  # 모델을 4bit로 로드
        bnb_4bit_quant_type="nf4",           # NormalFloat4
        bnb_4bit_use_double_quant=True,      # double quantization 사용
        bnb_4bit_compute_dtype=torch.float16 # 연산은 float16으로 수행
    )

    # 설정 반환
    return quant_config


# ==============================
# 4. 멀티모달 모델 로드 함수
# ==============================
def build_model(
    model_name,
    quant_config,
    device_map="auto",
    offload_folder="offload",
    use_gradient_checkpointing=True
):
    """
    QLoRA 설정을 적용한 멀티모달 모델을 로드한다.

    Parameters
    ----------
    model_name : str
        Hugging Face model id 또는 로컬 경로
    quant_config : BitsAndBytesConfig
        4bit QLoRA 설정
    device_map : str
        "auto" → GPU/CPU 자동 배치
    offload_folder : str
        GPU 메모리 부족 시 CPU/DISK offload 경로
    use_gradient_checkpointing : bool
        activation 저장 최소화 (메모리 절약)
    """

    # offload 폴더가 없으면 생성
    os.makedirs(offload_folder, exist_ok=True)

    # 멀티모달 모델 로드
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,                     # 모델 이름/경로
        trust_remote_code=True,         # Qwen custom code 허용
        quantization_config=quant_config,  # 4bit QLoRA 적용
        device_map=device_map,          # 장치 자동 배치
        offload_folder=offload_folder   # offload 경로
    )

    # generation cache 비활성화
    # → gradient checkpointing과 같이 쓰면 메모리 절약에 유리
    model.config.use_cache = False

    # gradient checkpointing 활성화
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # 모델 반환
    return model


# ==============================
# 5. LoRA 적용 함수
# ==============================
def apply_lora(
    model,
    r=16,
    alpha=32,
    dropout=0.05,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj")
):
    """
    LoRA를 모델에 적용한다.

    절차:
    1) prepare_model_for_kbit_training
       → k-bit 학습 시 LayerNorm 등 안정화
    2) LoraConfig 정의
    3) get_peft_model로 LoRA 삽입
    """

    # k-bit 학습을 위한 모델 전처리
    model = prepare_model_for_kbit_training(model)

    # LoRA 설정 정의
    lora_config = LoraConfig(
        r=r,                          # LoRA rank
        lora_alpha=alpha,             # scaling factor
        lora_dropout=dropout,         # dropout
        bias="none",                  # bias는 학습하지 않음
        task_type="CAUSAL_LM",        # autoregressive text generation
        target_modules=list(target_modules)
        # → attention projection 모듈만 LoRA 적용
    )

    # LoRA를 모델에 삽입
    model = get_peft_model(model, lora_config)

    # LoRA 적용된 모델 반환
    return model


# ==============================
# 6. 외부에서 사용할 통합 함수
# ==============================
def get_model_and_processor(
    model_name,
    device_map="auto",
    offload_folder="offload",
    use_gradient_checkpointing=True,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05
):
    """
    학습 및 추론에 필요한
    (model, processor)를 한 번에 구성하여 반환한다.
    """

    # Processor 생성
    processor = build_processor(model_name)

    # 4bit QLoRA 설정 생성
    quant_config = build_quant_config()

    # 모델 로드
    model = build_model(
        model_name=model_name,
        quant_config=quant_config,
        device_map=device_map,
        offload_folder=offload_folder,
        use_gradient_checkpointing=use_gradient_checkpointing
    )

    # LoRA 적용
    model = apply_lora(
        model=model,
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout
    )

    # 학습 가능한 파라미터 수 출력 (디버깅/확인용)
    try:
        model.print_trainable_parameters()
    except Exception:
        pass

    # 모델과 Processor 반환
    return model, processor


# ==============================
# 7. 단독 실행 시 동작 확인
# ==============================
if __name__ == "__main__":
    # 사용할 모델 이름
    model_name = "Qwen/Qwen3-VL-8B-Instruct"

    # 모델과 Processor 로드
    model, processor = get_model_and_processor(
        model_name=model_name,
        device_map="auto",
        offload_folder="offload",
        use_gradient_checkpointing=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05
    )

    # 정상 로드 확인
    print("[OK] model loaded:", type(model))
    print("[OK] processor loaded:", type(processor))
