# ImageNet 사전학습 모델 분류 & Fine-Tuning

PyTorch의 사전학습(pretrained) 모델을 활용한 이미지 분류 프로젝트입니다.

## 노트북 구성

### 1. `imagenet_classifier.ipynb` — ImageNet 1,000 클래스 분류

사전학습된 ResNet50 모델로 다양한 이미지를 1,000개 클래스로 분류합니다.

| 섹션 | 내용 |
|------|------|
| 사전학습 모델 로드 | ResNet50 (IMAGENET1K_V2, Top-1: 80.9%) |
| 클래스 탐색 | 1,000개 ImageNet 카테고리 키워드 검색 |
| 이미지 전처리 | `weights.transforms()` 자동 전처리 파이프라인 |
| Top-5 추론 | 단일/다중 이미지 추론 및 막대 차트 시각화 |
| 모델 비교 | ResNet18 / ResNet50 / MobileNetV2 / EfficientNet_B0 성능 비교 |

### 2. `finetune_classifier.ipynb` — Fine-Tuning (전이학습)

ImageNet 사전학습 ResNet50을 **airplane / cat / dog** 3클래스에 맞게 Fine-Tuning합니다.

| 섹션 | 내용 |
|------|------|
| Feature Extraction | 백본(Conv layers) 동결, FC 레이어만 학습 |
| Full Fine-Tuning | 전체 모델 재학습 (Differential Learning Rate) |
| 학습 곡선 비교 | 두 방법의 Loss / Accuracy 비교 차트 |
| Confusion Matrix | 클래스별 예측 정확도 시각화 |
| 개별 추론 | 테스트 이미지별 예측 결과 + 확률 차트 |
| Out-of-Sample 추론 | 학습/테스트에 없는 새 이미지로 추론 |

#### Fine-Tuning 데이터셋

| 구분 | 클래스 | 이미지 수 |
|------|--------|----------|
| 학습 (train) | airplane, cat, dog | 각 200장 (총 600장) |
| 테스트 (test) | airplane, cat, dog | 각 50장 (총 150장) |

## 핵심 개념

### 사전학습 모델 (Pretrained Model)

대규모 데이터셋(ImageNet, 120만장)으로 미리 학습된 모델의 가중치를 가져와 사용하는 방법입니다.

### Fine-Tuning 전략

```
[사전학습 ResNet50]              [Fine-Tuned ResNet50]
  Conv layers (ImageNet)   →     Conv layers (동결 또는 낮은 lr)
  FC: 2048 → 1000          →     FC: 2048 → 3 (커스텀 클래스)
```

| 방법 | 특징 | 장점 | 단점 |
|------|------|------|------|
| Feature Extraction | 백본 동결, FC만 학습 | 빠른 학습, 과적합 방지 | 정확도 한계 |
| Full Fine-Tuning | 전체 레이어 학습 | 더 높은 정확도 | 느림, 과적합 위험 |

## 실행 방법

### 요구 사항

```bash
pip install torch torchvision numpy pillow matplotlib requests
```

### 실행

```bash
jupyter notebook imagenet_classifier.ipynb    # ImageNet 분류
jupyter notebook finetune_classifier.ipynb    # Fine-Tuning
```

> 샘플 이미지는 노트북 실행 시 자동으로 다운로드됩니다.

## 기술 스택

- **PyTorch / torchvision** — 딥러닝 프레임워크 & 사전학습 모델
- **PIL (Pillow)** — 이미지 로딩 및 전처리
- **Matplotlib** — 시각화
- **NumPy** — 배열 연산
