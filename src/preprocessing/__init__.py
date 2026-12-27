"""이미지 개선 기법 6종. 기법 이름으로 전처리 함수를 고른다."""
from .contrast import clahe, gamma_correction, histogram_equalization
from .super_resolution import super_resolution, vdsr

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
