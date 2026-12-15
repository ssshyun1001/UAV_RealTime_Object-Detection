"""YOLOv8n 학습.

    python -m src.train --method gamma
"""
import argparse
import os

from .config import BATCH, DATASET_DIR, EPOCHS, IMG_SZ, METHODS, MODEL, RUNS_DIR, SEED, WORKERS


def train(method: str, epochs: int = EPOCHS, batch: int = BATCH, device: str | None = None):
    os.environ.setdefault("WANDB_MODE", "disabled")
    from ultralytics import YOLO

    data_yaml = DATASET_DIR / method / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} 없음 → 먼저 `python -m src.prepare_data --method {method}` 실행")

    model = YOLO(MODEL)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=IMG_SZ,
        project=str(RUNS_DIR / "train"),
        name=method,
        exist_ok=False,     # 같은 이름이 있으면 method2, method3 ... 로 새로 저장
        augment=False,
        seed=SEED,
        workers=WORKERS,
        plots=True,
        device=device,
    )
    print(f"[완료] best 가중치: {model.trainer.best}")
    return model.trainer.best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="baseline", choices=METHODS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--device", default=None, help="예: 0 (GPU), cpu")
    a = ap.parse_args()
    train(a.method, a.epochs, a.batch, a.device)
