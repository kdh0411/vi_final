# 🍳 조리 과정 요약 멀티모달 시스템 (vi_final)

본 프로젝트는 **짧은 요리 영상(YouTube Shorts / Reels 등)**을 입력으로 받아  
**전체 조리 과정을 단계별 텍스트로 요약하는 멀티모달 모델**을 구현하는 것을 목표로 한다.

영상의 시각 정보를 기반으로 조리 흐름을 이해하고,  
이를 사람이 읽기 쉬운 레시피 형태의 텍스트로 변환한다.

---

## 📌 프로젝트 개요

- **입력**: 짧은 요리 영상 (MP4)
- **출력**: 전체 조리 과정 요약 텍스트
- **핵심 아이디어**
  - 요리 영상을 step 단위로 분할
  - 각 step에서 대표 프레임 1장씩 추출
  - 시간 순서 프레임 시퀀스를 멀티모달 입력으로 사용

---

## 🧠 사용 모델 및 학습 방식

- **Base Model**: Qwen3-VL-8B-Instruct
- **학습 기법**
  - QLoRA (4-bit 양자화)
  - LoRA Adapter 기반 Fine-Tuning
- **특징**
  - 전체 모델 파인튜닝 없이 일부 파라미터만 학습
  - 16GB GPU 환경에서도 학습 가능

---

## 📂 코드 구성

vi_final/
├── dataset_module.py # 데이터셋 로딩 및 전처리
├── model_module.py # QLoRA + LoRA 모델 구성
├── train_qlora.py # 학습(SFT) 스크립트
├── inference.py # 추론 스크립트
├── tools/ # 데이터 전처리 보조 스크립트
└── README.md

---

## 📊 데이터셋

본 프로젝트는 **YouCook2 데이터셋**을 기반으로 구성되었다.

- 요리 1개 = 여러 step 프레임 시퀀스
- step별 대표 프레임을 사용해 시간 흐름 유지
- 학습용 JSONL(train / val / test) 생성

📎 데이터셋 다운로드 (Google Drive)  
https://drive.google.com/file/d/1ul0CxQhH-uZ0kopbQQZvyrfKvWnFR6oc/view?usp=sharing

> ⚠️ 데이터 크기 문제로 GitHub에는 포함하지 않음

---

## 🏋️‍♂️ 학습 방법

```bash
python3 train_qlora.py

Supervised Fine-Tuning(SFT)

Batch size = 1 (가변 프레임 시퀀스)

Cross-Entropy Loss

Epoch 단위로 LoRA Adapter 저장
