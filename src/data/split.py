"""train / val / test 분할. 모든 기법(baseline 포함)이 같은 이미지로 학습·평가되도록 한곳에서 관리한다."""
import random
from pathlib import Path

from ..config import DATASET_DIR, SEED, SPLIT_RATIO

SPLITS = ("train", "val", "test")
TEST_SOURCES = "test_sources.txt"       # 데이터셋마다 남겨두는 test 원본 이미지 경로


def split_pairs(items: list[tuple[Path, str]]) -> dict[str, list]:
    """(이미지 경로, 라벨) 목록을 파일명으로 정렬 → seed 고정 셔플 → 7:2:1 분할."""
    items = sorted(items, key=lambda x: x[0].name)
    random.Random(SEED).shuffle(items)
    n_train, n_val = int(len(items) * SPLIT_RATIO[0]), int(len(items) * SPLIT_RATIO[1])
    return {"train": items[:n_train],
            "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:]}


def read_test_sources(method: str) -> list[str]:
    return (DATASET_DIR / method / TEST_SOURCES).read_text(encoding="utf-8").splitlines()


def check_same_test_set(method: str):
    """이미 만들어진 다른 기법의 데이터셋과 test 이미지가 다르면 오류."""
    def names(m):
        return {Path(p).name for p in read_test_sources(m)}

    mine = names(method)
    for f in sorted(DATASET_DIR.glob(f"*/{TEST_SOURCES}")):
        other = f.parent.name
        if names(other) != mine:
            raise RuntimeError(f"test 이미지가 다릅니다: {method} ≠ {other} "
                               f"→ 두 기법 모두 `python -m src.data.build`로 다시 만들어주세요.")
