"""평가에 쓸 학습 가중치 찾기."""
import re
from pathlib import Path

from ..config import RUNS_DIR


def find_weights(method: str, weights: Path | None = None) -> Path:
    """직접 지정한 가중치가 없으면 가장 최근 학습의 best.pt를 고른다.

    같은 기법을 다시 학습하면 runs/train/ 아래에 gamma, gamma2, gamma3 ... 로 저장된다.
    """
    if weights is None:
        found = [d / "weights" / "best.pt" for d in (RUNS_DIR / "train").glob(f"{method}*")
                 if re.fullmatch(rf"{method}\d*", d.name)]
        found = [p for p in found if p.exists()]
        if not found:
            raise FileNotFoundError(f"학습된 가중치가 없습니다 → 먼저 `python -m src.modeling.train --method {method}` 실행")
        weights = max(found, key=lambda p: p.stat().st_mtime)
    print(f"[가중치] {weights}")
    return weights
