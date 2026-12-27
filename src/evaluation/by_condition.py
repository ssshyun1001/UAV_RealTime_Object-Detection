"""test 세트를 주야간 / 기상 조건별로 나눠 정확도 평가.

    python -m src.evaluation.by_condition --method gamma --by weather

결과: runs/eval/<method>/by_<night|weather>.csv
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

from ..config import DATASET_DIR, METHODS, NIGHT_NAMES, RUNS_DIR, WEATHER_NAMES
from ..data.split import check_same_test_set, read_test_sources
from .evaluate import accuracy
from .weights import find_weights

NAMES = {"night": NIGHT_NAMES, "weather": WEATHER_NAMES}


def group_test_images(method: str, by: str) -> dict[int, list[str]]:
    """원본 JSON의 env 코드별로 test 이미지(전처리 결과) 경로를 묶음."""
    img_dir = DATASET_DIR / method / "images" / "test"
    groups = defaultdict(list)
    for src in map(Path, read_test_sources(method)):
        # Sample_Data/Image/DT/x.jpg → Sample_Data/Labeling/DT/x.json
        js = src.parents[2] / "Labeling" / src.parent.name / f"{src.stem}.json"
        code = json.loads(js.read_text(encoding="utf-8"))["env"][by]
        groups[code].append(str(img_dir / src.name))
    return dict(sorted(groups.items()))


def evaluate_by(method: str, by: str, weights: Path | None = None, device=None) -> pd.DataFrame:
    from ultralytics import YOLO

    check_same_test_set(method)
    model = YOLO(str(find_weights(method, weights)))
    base = yaml.safe_load((DATASET_DIR / method / "data.yaml").read_text(encoding="utf-8"))
    out = RUNS_DIR / "eval" / method
    tmp = out / f"by_{by}"
    tmp.mkdir(parents=True, exist_ok=True)

    rows = []
    for code, images in group_test_images(method, by).items():
        # 이미지를 복사하지 않고 경로 목록(txt)으로 그룹을 지정
        listing, data_yaml = tmp / f"{code}.txt", tmp / f"{code}.yaml"
        listing.write_text("\n".join(images), encoding="utf-8")
        data_yaml.write_text(yaml.safe_dump({**base, "test": str(listing)}, sort_keys=False,
                                            allow_unicode=True), encoding="utf-8")
        summary, _ = accuracy(model, data_yaml, "test", device)
        rows.append({"조건": NAMES[by].get(code, code), "이미지 수": len(images), **summary})

    df = pd.DataFrame(rows)
    df.to_csv(out / f"by_{by}.csv", index=False, encoding="utf-8-sig")
    print(df.to_markdown(index=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="baseline", choices=METHODS)
    ap.add_argument("--by", default="weather", choices=list(NAMES))
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    evaluate_by(a.method, a.by, a.weights, a.device)
