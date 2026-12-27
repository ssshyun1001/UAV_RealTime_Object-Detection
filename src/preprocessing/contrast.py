"""명암 대비 기법 3종: 히스토그램 평활화, CLAHE, 감마 보정.

모든 함수는 BGR uint8 이미지를 받아 BGR uint8 이미지를 반환한다.
"""
from functools import lru_cache

import cv2
import numpy as np

GAMMA = 1.2            # out = in ** GAMMA
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """밝기(Y) 채널에만 전역 히스토그램 평활화 적용 (색상 보존)."""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def clahe(img: np.ndarray) -> np.ndarray:
    """밝기(Y) 채널에 CLAHE 적용."""
    # CLAHE 객체는 내부 버퍼를 재사용해서 스레드 간 공유가 안전하지 않음 → 호출마다 생성
    op = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[..., 0] = op.apply(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


@lru_cache(maxsize=4)
def _gamma_lut(gamma: float) -> np.ndarray:
    return np.array([(i / 255.0) ** gamma * 255 for i in range(256)], dtype=np.uint8)


def gamma_correction(img: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """룩업 테이블 기반 감마 보정 (픽셀당 연산 1회라 매우 빠름)."""
    return cv2.LUT(img, _gamma_lut(gamma))
