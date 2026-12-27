"""데이터셋 통계: 객체 비율, 주야간·기상·파도 분포, 해상도.

    python -m src.data.statistics

결과: outputs/statistics/*.csv
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from ..config import NIGHT_NAMES, OUTPUTS_DIR, RAW_DIR, SUB_TO_KO, WEATHER_NAMES
from .labels import list_pairs


def ratio_table(counter: Counter, names: dict | None = None) -> pd.DataFrame:
    """개수와 비율(%) 표. names가 있으면 코드를 이름으로 바꾸고, 없는 코드는 그대로 표시."""
    total = sum(counter.values())
    keys = sorted(counter, key=lambda k: (k is None, k))
    return pd.DataFrame({
        "항목": [(names or {}).get(k, k) for k in keys],
        "개수": [counter[k] for k in keys],
        "비율(%)": [round(counter[k] / total * 100, 2) for k in keys],
    })


def compute(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    count = defaultdict(Counter)
    area = defaultdict(list)            # 클래스별 (박스 넓이 / 이미지 넓이)
    n_images = 0

    for _, json_path in list_pairs(raw_dir):
        d = json.loads(json_path.read_text(encoding="utf-8"))
        W, H, env = d["image"]["width"], d["image"]["height"], d.get("env", {})
        n_images += 1
        for key in ("night", "weather", "wave"):
            count[key][env.get(key)] += 1
        count["resolution"][f"{W}x{H}"] += 1

        objects = [a for a in d.get("annotations", []) if a.get("sub_class") in SUB_TO_KO]
        count["objects_per_image"][len(objects)] += 1
        for a in objects:
            w, h = a["bounding_box"][:2]
            count["class"][a["sub_class"]] += 1
            area[a["sub_class"]].append(w * h / (W * H) * 100)

    if not n_images:
        raise FileNotFoundError(f"이미지-JSON 쌍이 없습니다: {raw_dir}")

    classes = ratio_table(count["class"], SUB_TO_KO)
    classes["평균 크기(이미지 대비 %)"] = [round(sum(area[k]) / len(area[k]), 3) for k in sorted(area)]
    n_objects = sum(count["class"].values())
    return {
        "summary": pd.DataFrame([{"이미지 수": n_images, "객체 수": n_objects,
                                  "이미지당 평균 객체 수": round(n_objects / n_images, 2)}]),
        "class": classes,
        "day_night": ratio_table(count["night"], NIGHT_NAMES),
        "weather": ratio_table(count["weather"], WEATHER_NAMES),
        "wave": ratio_table(count["wave"]),
        "objects_per_image": ratio_table(count["objects_per_image"]),
        "resolution": ratio_table(count["resolution"]),
    }


TITLES = {"summary": "전체", "class": "클래스별 객체 비율", "day_night": "주야간 비율", "weather": "기상 비율",
          "wave": "파도 단계 비율", "objects_per_image": "이미지당 객체 수", "resolution": "해상도"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    a = ap.parse_args()

    out = OUTPUTS_DIR / "statistics"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in compute(a.raw_dir).items():
        print(f"\n[{TITLES[name]}]\n{df.to_markdown(index=False)}")
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n[저장] {out}")
