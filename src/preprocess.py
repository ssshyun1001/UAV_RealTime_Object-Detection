"""이미지 개선 기법 6종 (명암 대비 3종 + 초해상화 3종).

모든 함수는 BGR uint8 이미지를 받아 BGR uint8 이미지를 반환한다.
"""
from functools import lru_cache

import cv2
import numpy as np

from .config import SR_MODEL_DIR

# TODO: 논문 실험에 쓴 파라미터 값으로 맞추기
GAMMA = 1.5            # > 1 이면 어두운 영역이 밝아짐 (out = in ** (1/GAMMA))
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
SR_SCALE = 2


# ---------- 명암 대비 ----------
def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """밝기(Y) 채널에만 전역 히스토그램 평활화 적용 (색상 보존)."""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


@lru_cache(maxsize=1)
def _clahe():
    return cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)


def clahe(img: np.ndarray) -> np.ndarray:
    """LAB의 L 채널에 CLAHE 적용."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _clahe().apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


@lru_cache(maxsize=4)
def _gamma_lut(gamma: float) -> np.ndarray:
    return np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)


def gamma_correction(img: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """룩업 테이블 기반 감마 보정 (픽셀당 연산 1회라 매우 빠름)."""
    return cv2.LUT(img, _gamma_lut(gamma))


# ---------- 초해상화 (OpenCV dnn_superres, opencv-contrib-python 필요) ----------
SR_WEIGHTS = {
    "fsrcnn": ("fsrcnn", f"FSRCNN_x{SR_SCALE}.pb"),
    "espcn": ("espcn", f"ESPCN_x{SR_SCALE}.pb"),
}


@lru_cache(maxsize=None)
def _sr_model(method: str):
    from cv2 import dnn_superres

    algo, fname = SR_WEIGHTS[method]
    path = SR_MODEL_DIR / fname
    if not path.exists():
        raise FileNotFoundError(f"초해상화 가중치가 없습니다: {path} (README의 '초해상화 가중치' 참고)")
    sr = dnn_superres.DnnSuperResImpl_create()
    sr.readModel(str(path))
    sr.setModel(algo, SR_SCALE)
    return sr


def super_resolution(img: np.ndarray, method: str) -> np.ndarray:
    return _sr_model(method).upsample(img)


def vdsr(img: np.ndarray) -> np.ndarray:
    # OpenCV dnn_superres는 VDSR을 지원하지 않음 → 당시 사용한 구현을 확인해 채워넣기
    raise NotImplementedError("VDSR 구현은 아직 옮기지 않았습니다.")


# ---------- 디스패처 ----------
_FUNCS = {
    "baseline": lambda img: img,
    "he": histogram_equalization,
    "clahe": clahe,
    "gamma": gamma_correction,
    "fsrcnn": lambda img: super_resolution(img, "fsrcnn"),
    "espcn": lambda img: super_resolution(img, "espcn"),
    "vdsr": vdsr,
}


def get_preprocessor(method: str):
    if method not in _FUNCS:
        raise ValueError(f"알 수 없는 전처리 기법: {method} (가능: {list(_FUNCS)})")
    return _FUNCS[method]
