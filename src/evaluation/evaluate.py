"""정확도(mAP50, mAP50:95, Recall)와 실시간성(FPS) 평가.

    python -m src.evaluation.evaluate --method gamma
    python -m src.evaluation.evaluate --summary

결과: runs/eval/<method>/metrics.json, per_class.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from ..config import BATCH, CLASS_NAMES, DATASET_DIR, IMG_SZ, METHODS, RUNS_DIR
from ..data.split import check_same_test_set, read_test_sources
from .fps import fps
from .weights import find_weights


def accuracy(model, data_yaml: Path, split: str, device=None) -> tuple[dict, pd.DataFrame]:
    m = model.val(data=str(data_yaml), split=split, batch=BATCH, imgsz=IMG_SZ,
                  device=device, plots=False, verbose=False)
    b = m.box
    summary = {"precision": b.mp, "recall": b.mr, "mAP50": b.map50, "mAP50_95": b.map}
    rows = []
    for i, cls in enumerate(m.ap_class_index):
        p, r, ap50, ap = b.class_result(i)
        rows.append({"class": CLASS_NAMES[int(cls)], "precision": p, "recall": r,
                     "mAP50": ap50, "mAP50_95": ap})
    return {k: round(float(v), 4) for k, v in summary.items()}, pd.DataFrame(rows).round(4)


def evaluate(method: str, weights: Path | None = None, device=None):
    from ultralytics import YOLO

    check_same_test_set(method)     # 모든 기법을 같은 test 이미지로 비교
    weights = find_weights(method, weights)
    data_dir = DATASET_DIR / method
    model = YOLO(str(weights))

    result = {"method": method, "weights": str(weights)}
    per_class = None
    for split in ("train", "test"):
        result[split], df = accuracy(model, data_dir / "data.yaml", split, device)
        if split == "test":
            per_class = df

    result["fps"] = fps(model, method, read_test_sources(method), device=device)

    out = RUNS_DIR / "eval" / method
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    per_class.to_csv(out / "per_class.csv", index=False, encoding="utf-8-sig")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(per_class.to_string(index=False))
    print(f"[저장] {out}")
    return result


def summarize():
    """runs/eval/*/metrics.json 을 모아 논문 표 1 형식으로 출력."""
    rows = []
    for f in sorted((RUNS_DIR / "eval").glob("*/metrics.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({
            "Model": r["method"],
            "Train mAP50": r["train"]["mAP50"], "Train mAP50:95": r["train"]["mAP50_95"],
            "Train Recall": r["train"]["recall"],
            "Test mAP50": r["test"]["mAP50"], "Test mAP50:95": r["test"]["mAP50_95"],
            "Test Recall": r["test"]["recall"], "FPS": r["fps"],
        })
    df = pd.DataFrame(rows)
    print(df.to_markdown(index=False))
    df.to_csv(RUNS_DIR / "eval" / "summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="baseline", choices=METHODS)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--summary", action="store_true", help="평가 결과 전체를 표로 요약")
    a = ap.parse_args()
    summarize() if a.summary else evaluate(a.method, a.weights, a.device)
