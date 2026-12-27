"""실시간성(FPS) 측정."""
import time

import cv2

from ..config import IMG_SZ
from ..preprocessing import get_preprocessor


def fps(model, method: str, sources: list[str], warmup: int = 10, device=None) -> float:
    """원본 이미지 1장당 '전처리 + 추론' 시간 기준 FPS. (디스크 읽기 시간은 제외)"""
    preprocess = get_preprocessor(method)

    def run(path: str) -> float:
        img = cv2.imread(path)      # 메모리를 아끼려고 한 장씩 읽음
        start = time.perf_counter()
        model.predict(preprocess(img), imgsz=IMG_SZ, device=device, verbose=False)
        return time.perf_counter() - start

    for path in sources[:warmup]:
        run(path)
    return round(len(sources) / sum(run(path) for path in sources), 2)
