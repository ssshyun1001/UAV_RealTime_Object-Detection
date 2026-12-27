# 전처리 기반 감시·정찰 무인기를 위한 실시간 객체 탐지

**Real-Time Object Detection for UAV Surveillance using Preprocessing Techniques**

> 🏆 **2025 공군사관학교 미래 항공우주 학술대회 장려상 (1분과)** · 한국항공우주산업(KAI) 후원 · 2025.12.04

저조도·악천후·저해상도 환경에서 이미지 개선 기법 6가지를 비교했습니다. 각 기법을 YOLOv8n에 적용해 **정확도(mAP, Recall)와 실시간성(FPS)을 함께 검증**하고, 무인기 탑재 환경에 가장 적합한 전처리 기법을 찾았습니다.

---

## 📌 핵심 결과

**감마 보정(Gamma Correction)** 이 정확도와 실시간성의 균형이 가장 좋았습니다.

| 지표 (Test) | 원본(Baseline) | 감마 보정 | 변화 |
|---|---|---|---|
| mAP50 | 0.9776 | **0.9811** | +0.35%p |
| mAP50:95 | 0.7684 | **0.7746** | +0.62%p |
| Recall | 0.9268 | **0.9455** | +1.87%p |
| FPS | 106.50 | **67.95** | 실시간 기준(≥30) 충족 |

- 초해상화 모델 ESPCN은 정확도가 비슷했지만(mAP50 0.9808, Recall 0.9536) **FPS가 0.28**이라 실시간 처리가 불가능했습니다.
- 군사 감시에서는 오탐(FP)보다 **미탐(FN)이 더 치명적**입니다. 그래서 Recall을 높이면서 실시간 처리도 되는 감마 보정을 최종 기법으로 선정했습니다.

---

## 🧭 연구 배경

- 2022년 12월 북한 무인기 5대가 약 7시간 동안 서울·강화·파주 상공을 침범했고, 오물 풍선 같은 새로운 형태의 도발도 이어지고 있습니다.
- 무인기 기반 감시·정찰 체계는 **야간·악천후·저해상도** 환경에서도 정확하고 빠르게 동작해야 합니다.
- 기존 이미지 개선 연구는 **정확도에만 집중**했고, 실시간성을 확보한 연구는 **이미지 품질 개선을 충분히 고려하지 않았습니다.**
- 이 연구는 두 가지를 **동시에** 평가해서 무인기 탑재 환경에 맞는 전처리 전략을 제시합니다.

---

## 🔬 연구 흐름

```
1. Data Collection      2. Image Preprocessing     3. Modeling             4. Validation
─────────────────       ──────────────────────     ──────────────────      ─────────────────
AI Hub 군 경계 작전      명암 대비                   YOLOv8n                 Real-Time
환경 합성데이터(2024)    - Histogram Equalization    Input 640×640           - FPS
- EO 7,120장            - CLAHE                    Epochs 30
- 1920×1080             - Gamma Correction         Batch 16                Accuracy
                        초해상화 (×2)               AdamW (lr=0.000769)     - mAP50
                        - FSRCNN / ESPCN / VDSR                            - mAP50:95
                                                                           - Recall
```

### 이미지 개선 기법

| 구분 | 기법 | 특징 |
|---|---|---|
| 명암 대비 | Histogram Equalization | 누적분포함수로 픽셀 분포를 고르게 펴서 대비 향상 |
| | CLAHE | 타일 단위로 평활화하고 상한선을 둬서 노이즈 증폭 억제 |
| | Gamma Correction | 비선형 변환으로 이미지의 밝기를 조정. 픽셀 단위 연산이라 가벼움 |
| 초해상화 | FSRCNN | 저해상도 입력에서 바로 특징을 뽑고 역합성곱으로 복원 |
| | ESPCN | 서브픽셀 합성곱(Pixel Shuffle)으로 연산량 감소 |
| | VDSR | 깊은 CNN과 잔차 학습으로 복원 품질에 초점 |

---

## 📊 전체 실험 결과

### 표 1. 전처리 기법별 성능 및 처리 속도

| Model | Train mAP50 | Train mAP50:95 | Train Recall | Test mAP50 | Test mAP50:95 | Test Recall | FPS |
|---|---|---|---|---|---|---|---|
| Baseline | 0.9818 | 0.7810 | 0.9476 | 0.9776 | 0.7684 | 0.9268 | 106.50 |
| Histogram Equalization | 0.9791 | 0.7554 | 0.9387 | 0.9717 | 0.7539 | 0.9492 | 52.51 |
| CLAHE | 0.9841 | 0.7838 | 0.9502 | 0.9745 | 0.7707 | 0.9387 | 11.18 |
| **Gamma Correction** | **0.9832** | **0.7786** | **0.9561** | **0.9811** | **0.7746** | **0.9455** | **67.95** |
| FSRCNN | 0.9846 | 0.7884 | 0.9531 | 0.9742 | 0.7768 | 0.9411 | 0.22 |
| ESPCN | 0.9851 | 0.7875 | 0.9569 | 0.9808 | 0.7788 | 0.9536 | 0.28 |
| VDSR | 0.9833 | 0.7790 | 0.9548 | 0.9758 | 0.7698 | 0.9440 | 0.33 |

> 위 표는 논문에 실린 수치입니다. 이 저장소의 코드는 모든 기법의 데이터 분할을 통일하고 VDSR 가중치 적용을 수정했으므로, 다시 실행하면 Baseline과 VDSR을 중심으로 결과가 다를 수 있습니다. FPS는 실행 환경과 측정 방식에 따라 달라집니다.

### 표 2. 클래스별 탐지 성능 (감마 보정, Test)

| Class | mAP50 | mAP50:95 | Recall |
|---|---|---|---|
| 어선 | 0.969 | 0.767 | 0.947 |
| 군함 | 0.986 | 0.816 | 0.937 |
| 상선 | 0.968 | 0.795 | 0.978 |
| 고정익 유인기 | 0.992 | 0.823 | 0.965 |
| 회전익 유인기 | 0.995 | 0.875 | 1.000 |
| 무인기 | 0.988 | 0.751 | 0.937 |
| 조류 | 0.961 | 0.427 | 0.831 |
| 전단(삐라) | 0.976 | 0.808 | 0.915 |
| 오물 풍선 | 0.995 | 0.910 | 1.000 |

조류(bird)는 객체가 작고 다른 객체와 비슷하게 보여서 상대적으로 성능이 낮았습니다. 클래스별로 최적화된 전처리 설계가 향후 과제입니다.

---

## 🗂 데이터셋

**AI Hub – [군 경계 작전 환경 합성데이터 (2024)](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71856)**

- 서북도서(연평도, 백령도)의 실제 해안 촬영 이미지를 바탕으로 3D 합성 기술로 만든 데이터
- 가시광선(EO) 이미지만 사용, 1920×1080, 이미지마다 JSON 어노테이션(계절·주야간·기상·파도·bbox) 포함
- 9개 클래스: 어선, 군함, 상선, 고정익 유인기, 회전익 유인기, 무인기, 조류, 전단(삐라), 오물 풍선
- 이미지당 객체 1~3개, 총 16,523개 객체
- 주간 50.10% / 야간 49.90%. 기상 6종(맑음·흐림·비·해무 1~3단계)과 파도 7단계가 고르게 분포

| 구분 | 이미지 수 | 비고 |
|---|---|---|
| 논문 실험 | EO 7,120장 | Train : Val : Test = 7 : 2 : 1, seed 42 |
| 이 레포 동작 확인용 샘플 | EO 652장 (주간 286 / 야간 366) | AI Hub 샘플 데이터 |

> ⚠️ AI Hub 이용약관에 따라 **데이터는 이 레포에 포함하지 않았습니다.** AI Hub에서 직접 받아서 아래 구조로 넣어주세요.

```
Sample_Data/
├── Image/
│   ├── DT/   # 주간 이미지 (EO_SU_DT_*.jpg)
│   └── NT/   # 야간 이미지 (EO_SU_NT_*.jpg)
└── Labeling/
    ├── DT/   # 주간 라벨 (*.json)
    └── NT/   # 야간 라벨 (*.json)
```

---

## ⚙️ 실험 환경

| 항목 | 값 |
|---|---|
| Model | YOLOv8n (Ultralytics) |
| Input size | 640 × 640 |
| Epochs / Batch | 30 / 16 |
| Optimizer | AdamW (lr 0.01 설정, Ultralytics 자동 조정으로 실제 적용값 0.000769) |
| SR 배율 | ×2 |
| 플랫폼 | Google Colab Pro+ |
| GPU | NVIDIA Tesla T4 (VRAM 15GB) |
| CPU / RAM | 2코어 / 12GB |
| CUDA | 12.6 |
| 주요 라이브러리 | ultralytics 8.3.20, opencv-contrib-python 4.12.0.88, numpy 2.0.2 |

---

## 🚀 실행 방법

### 설치

```bash
pip install -r requirements.txt

# ultralytics가 함께 설치하는 opencv-python은 초해상화용 opencv-contrib-python과 충돌하므로 정리
pip uninstall -y opencv-python opencv-python-headless
pip install --force-reinstall --no-deps opencv-contrib-python==4.12.0.88

# 확인: OK가 나오면 정상
python -c "from cv2 import dnn_superres; dnn_superres.DnnSuperResImpl_create(); print('OK')"
```

### 실행

```bash
# 1. 데이터 통계 (객체 비율, 주야간·기상 분포 등)  →  outputs/statistics/
python -m src.data.statistics

# 2. AI Hub JSON → YOLO 변환 + 전처리 적용 + 7:2:1 분할  →  datasets/<method>/
python -m src.data.build --method gamma

# 3. YOLOv8n 학습  →  runs/train/<method>/
python -m src.modeling.train --method gamma

# 4. 정확도(mAP50, mAP50:95, Recall) + FPS 평가  →  runs/eval/<method>/
python -m src.evaluation.evaluate --method gamma

# 5. 주야간(night)·기상(weather) 조건별 정확도  →  runs/eval/<method>/
python -m src.evaluation.by_condition --method gamma --by weather

# 6. 예측 결과 시각화 (Pred=초록, GT=빨강)  →  assets/predictions/<method>/
python -m src.evaluation.visualize --method gamma

# 전체 기법 결과를 표 1 형식으로 요약
python -m src.evaluation.evaluate --summary
```

`--method`: `baseline` · `he` · `clahe` · `gamma` · `fsrcnn` · `espcn` · `vdsr`

- 평가와 시각화는 해당 기법의 **가장 최근 학습 가중치**를 씁니다. 다른 가중치는 `--weights`로 지정합니다.
- 이 코드의 **FPS**는 원본 이미지 1장당 **전처리 + 추론** 시간으로 측정합니다. 그래서 초해상화 기법은 FPS가 크게 떨어집니다.
- Baseline을 포함한 모든 기법이 같은 분할(파일명 정렬 후 seed 42 셔플)을 씁니다. 평가할 때 test 이미지가 기법 간에 다르면 오류로 알려줍니다.
- 초해상화 가중치는 `models/sr/`에 넣어주세요.
  - `FSRCNN_x2.pb`, `ESPCN_x2.pb`: [OpenCV dnn_superres](https://github.com/opencv/opencv_contrib/tree/master/modules/dnn_superres)
  - `model_epoch_50.pth` (VDSR): [pytorch-vdsr](https://github.com/twtygqyy/pytorch-vdsr/tree/master/model)

### 프로젝트 구조

```
src/
├── config.py                  # 경로·클래스·하이퍼파라미터
├── data/
│   ├── labels.py              # 이미지-JSON 매칭, YOLO 라벨 변환 (960×540 미만 제외)
│   ├── split.py               # 모든 기법 공통 7:2:1 분할
│   ├── build.py               # 전처리 적용 + YOLO 데이터셋 생성
│   └── statistics.py          # 객체 비율, 주야간·기상·파도 분포, 해상도
├── preprocessing/
│   ├── contrast.py            # HE, CLAHE, 감마 보정
│   ├── super_resolution.py    # FSRCNN, ESPCN, VDSR
│   └── gamma_grid.py          # 감마 값별(0.4~1.8) 비교 이미지
├── modeling/
│   └── train.py               # YOLOv8n 학습
└── evaluation/
    ├── evaluate.py            # mAP / Recall / 클래스별 성능 + 전체 요약
    ├── fps.py                 # 전처리 + 추론 속도
    ├── weights.py             # 가장 최근 학습 가중치 선택
    ├── by_condition.py        # 주야간·기상 조건별 성능
    └── visualize.py           # GT vs 예측 시각화
```

---

## 👩‍💻 Contributors

서울여자대학교 데이터사이언스학과

- 윤서현‡ · 박정원‡ · 공다원‡ (‡ 공동 1저자)
- 박민서* (교신저자)

---

## 📎 한계 및 향후 연구

- 실제 군사 데이터는 보안 제약이 있어서 **3D 합성 데이터**를 사용했습니다. 실제 운용 환경과는 성능 차이가 날 수 있습니다.
- 앞으로 실제 작전 환경 데이터나 실제 무인기 탑재 환경(임베디드 보드)에서 추가 검증이 필요합니다.
