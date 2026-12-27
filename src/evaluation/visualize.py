"""예측 결과 시각화 (Pred = 초록, GT = 빨강) → assets/predictions/<method>/

    python -m src.evaluation.visualize --method gamma --n 5
"""
import argparse
import random
from pathlib import Path

import cv2

from ..config import ASSETS_DIR, CLASS_NAMES, DATASET_DIR, METHODS, RUNS_DIR, SEED

GREEN, RED = (0, 255, 0), (0, 0, 255)   # BGR


def draw_gt(img, label_path: Path):
    H, W = img.shape[:2]
    if not label_path.exists():
        return
    for line in label_path.read_text(encoding="utf-8").splitlines():
        cls, xc, yc, w, h = map(float, line.split())
        x1, y1 = int((xc - w / 2) * W), int((yc - h / 2) * H)
        x2, y2 = int((xc + w / 2) * W), int((yc + h / 2) * H)
        cv2.rectangle(img, (x1, y1), (x2, y2), RED, 2)
        cv2.putText(img, f"GT:{CLASS_NAMES[int(cls)]}", (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)


def draw_pred(img, result):
    for box, cls, conf in zip(result.boxes.xyxy.cpu().numpy(),
                              result.boxes.cls.cpu().numpy(),
                              result.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, 2)
        cv2.putText(img, f"{CLASS_NAMES[int(cls)]} {conf:.2f}", (x1, y2 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)


def visualize(method: str, n: int = 5, weights: Path | None = None, conf: float = 0.25):
    from ultralytics import YOLO

    weights = weights or RUNS_DIR / "train" / method / "weights" / "best.pt"
    data_dir = DATASET_DIR / method
    test_imgs = sorted((data_dir / "images" / "test").glob("*.jpg"))
    random.seed(SEED)
    samples = random.sample(test_imgs, min(n, len(test_imgs)))

    out = ASSETS_DIR / "predictions" / method
    out.mkdir(parents=True, exist_ok=True)
    for r in YOLO(str(weights)).predict([str(p) for p in samples], conf=conf, verbose=False):
        img = r.orig_img.copy()
        stem = Path(r.path).stem
        draw_gt(img, data_dir / "labels" / "test" / f"{stem}.txt")
        draw_pred(img, r)
        cv2.imwrite(str(out / f"{stem}.jpg"), img)
    print(f"[저장] {out} ({len(samples)}장)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="baseline", choices=METHODS)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--weights", type=Path, default=None)
    a = ap.parse_args()
    visualize(a.method, a.n, a.weights)
