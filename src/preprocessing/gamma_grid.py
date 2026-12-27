"""감마 값별(0.4 ~ 1.8, 0.2 간격) 비교 이미지 생성 → outputs/gamma_grid/gamma_gXX/

    python -m src.preprocessing.gamma_grid --n 20
"""
import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

from ..config import JPEG_QUALITY, OUTPUTS_DIR, RAW_DIR
from ..data.labels import list_pairs
from .contrast import gamma_correction

GAMMAS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]


def make_grid(raw_dir: Path = RAW_DIR, n: int | None = None):
    images = [img for img, _ in list_pairs(raw_dir)]
    if n:
        images = images[::max(1, len(images) // n)][:n]     # 주간·야간이 고루 섞이도록 등간격 추출

    out = OUTPUTS_DIR / "gamma_grid"
    dirs = {g: out / f"gamma_g{round(g * 10):02d}" for g in GAMMAS}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for path in tqdm(images, desc="gamma grid"):
        img = cv2.imread(str(path))
        for g, d in dirs.items():
            cv2.imwrite(str(d / path.name), gamma_correction(img, g),
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY["gamma"]])
    print(f"[저장] {out} (이미지 {len(images)}장 × 감마 {len(GAMMAS)}개)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--n", type=int, default=None, help="사용할 이미지 수 (기본: 전체)")
    a = ap.parse_args()
    make_grid(a.raw_dir, a.n)
