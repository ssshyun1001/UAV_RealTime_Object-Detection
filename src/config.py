"""프로젝트 전역 설정: 경로, 클래스, 하이퍼파라미터."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ----- 경로 -----
RAW_DIR = ROOT / "Sample_Data"          # AI Hub 원본 (Image/{DT,NT}, Labeling/{DT,NT})
DATASET_DIR = ROOT / "datasets"         # 전처리별 YOLO 데이터셋 (datasets/<method>/)
RUNS_DIR = ROOT / "runs"                # 학습/평가 결과
ASSETS_DIR = ROOT / "assets"            # README용 결과 이미지
SR_MODEL_DIR = ROOT / "models" / "sr"   # 초해상화 가중치 (ESPCN_x2.pb 등)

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
SUB_TO_YOLO = {sub: i for i, sub in enumerate(SUB_TO_NAME)}
CLASS_NAMES = list(SUB_TO_NAME.values())

# ----- 데이터 -----
MIN_W, MIN_H = 960, 540                 # 이보다 작은 이미지는 제외
SPLIT_RATIO = (0.7, 0.2, 0.1)           # train : val : test
SEED = 42

# ----- 학습 -----
MODEL = "yolov8n.pt"
EPOCHS = 30
BATCH = 16
IMG_SZ = 640
WORKERS = 2

# ----- 전처리 기법 -----
METHODS = ["baseline", "he", "clahe", "gamma", "fsrcnn", "espcn", "vdsr"]
