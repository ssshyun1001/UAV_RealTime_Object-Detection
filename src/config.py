"""프로젝트 전역 설정: 경로, 클래스, 하이퍼파라미터."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ----- 경로 -----
RAW_DIR = ROOT / "Sample_Data"          # AI Hub 원본 (Image/{DT,NT}, Labeling/{DT,NT})
DATASET_DIR = ROOT / "datasets"         # 전처리별 YOLO 데이터셋 (datasets/<method>/)
RUNS_DIR = ROOT / "runs"                # 학습/평가 결과
OUTPUTS_DIR = ROOT / "outputs"         # 데이터 통계, 감마 비교 이미지
ASSETS_DIR = ROOT / "assets"            # README용 결과 이미지
SR_MODEL_DIR = ROOT / "models" / "sr"   # 초해상화 가중치 (README 참고)

TIMES = {"day": "DT", "night": "NT"}

# ----- 클래스 (AI Hub sub_class 코드 → YOLO 클래스) -----
SUB_TO_NAME = {
    11: "fishing_vessel",   # 어선
    12: "warship",          # 군함
    13: "merchant_ship",    # 상선
    21: "fixed_wing",       # 고정익 유인기
    22: "rotary_wing",      # 회전익 유인기
    23: "uav",              # 무인기
    31: "bird",             # 조류
    41: "leaflet",          # 전단(삐라)
    42: "trash_bomb",       # 오물 풍선
}
SUB_TO_KO = {
    11: "어선", 12: "군함", 13: "상선", 21: "고정익 유인기", 22: "회전익 유인기",
    23: "무인기", 31: "조류", 41: "전단(삐라)", 42: "오물 풍선",
}
SUB_TO_YOLO = {sub: i for i, sub in enumerate(SUB_TO_NAME)}
CLASS_NAMES = list(SUB_TO_NAME.values())

# ----- 촬영 환경 코드 (AI Hub env 필드) -----
NIGHT_NAMES = {1: "주간", 2: "야간"}
WEATHER_NAMES = {1: "맑음", 2: "흐림", 3: "비", 4: "눈",
                 5: "해무 1단계", 6: "해무 2단계", 7: "해무 3단계"}

# ----- 데이터 -----
MIN_W, MIN_H = 960, 540                 # 이보다 작은 이미지는 제외
SPLIT_RATIO = (0.7, 0.2, 0.1)           # train : val : test (모든 기법 공통)
SEED = 42

# ----- 학습 (논문 실험과 동일) -----
MODEL = "yolov8n.pt"
EPOCHS = 30
BATCH = 16
IMG_SZ = 640
OPTIMIZER = "AdamW"
# 논문 실험은 lr 0.01 설정 + optimizer="auto"로 실행됐고, 이때 Ultralytics가 실제로 적용한 값이 아래와 같다.
LR0 = 0.000769                          # 0.002 * 5 / (4 + 클래스 수 9)
MOMENTUM = 0.9
WARMUP_BIAS_LR = 0.0
WORKERS = 2

# ----- 전처리 기법 -----
METHODS = ["baseline", "he", "clahe", "gamma", "fsrcnn", "espcn", "vdsr"]
SR_METHODS = ("fsrcnn", "espcn", "vdsr")

# 처리 이미지 저장 품질 (논문 실험 값, baseline은 원본 복사)
JPEG_QUALITY = {"he": 100, "clahe": 95, "gamma": 95, "fsrcnn": 90, "espcn": 90, "vdsr": 90}
