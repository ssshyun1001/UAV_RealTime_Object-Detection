"""실시간성(FPS) 측정."""
import time

import cv2

from ..config import IMG_SZ
from ..preprocessing import get_preprocessor


def fps(model, method: str, sources: list[str], warmup: int = 10, device=None) -> float:
    """원본 이미지 1장당 '전처리 + 추론' 시간 기준 FPS. (디스크 읽기 시간은 제외)"""
    preprocess = get_preprocessor(method)
    imgs = [cv2.imread(s) for s in sources]

    for img in imgs[:warmup]:
        model.predict(preprocess(img), imgsz=IMG_SZ, device=device, verbose=False)

    start = time.perf_counter()
    for img in imgs:
        model.predict(preprocess(img), imgsz=IMG_SZ, device=device, verbose=False)
    return round(len(imgs) / (time.perf_counter() - start), 2)
