"""AI Hub JSON → YOLO 데이터셋 생성 (+ 전처리 적용).

    python -m src.prepare_data --method gamma

결과: datasets/<method>/{images,labels}/{train,val,test}, data.yaml, test_sources.txt
모든 기법이 같은 seed로 분할하므로 train/val/test 구성이 기법 간에 동일하다.
"""
import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import yaml
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .config import (CLASS_NAMES, DATASET_DIR, MIN_H, MIN_W, RAW_DIR, SEED,
                     SPLIT_RATIO, SUB_TO_YOLO, TIMES)
from .preprocess import get_preprocessor

SPLITS = ("train", "val", "test")


def list_pairs(raw_dir: Path) -> list[tuple[Path, Path]]:
    """주간 → 야간 순서로 (이미지, JSON) 짝을 파일명 기준으로 매칭."""
    pairs = []
    for code in TIMES.values():
        imgs = {p.stem: p for p in (raw_dir / "Image" / code).glob("*.jpg")}
        jsons = {p.stem: p for p in (raw_dir / "Labeling" / code).glob("*.json")}
        pairs += [(imgs[s], jsons[s]) for s in sorted(imgs.keys() & jsons.keys())]
    return pairs


def json_to_yolo(json_path: Path) -> str | None:
    """AI Hub 어노테이션을 YOLO txt 라벨로 변환. 쓸 수 없는 경우 None.

    AI Hub bounding_box 형식은 [w, h, x1, y1] (픽셀 단위).
    """
    d = json.loads(json_path.read_text(encoding="utf-8"))
    W, H = d["image"]["width"], d["image"]["height"]
    if not W or not H or W < MIN_W or H < MIN_H:
        return None

    lines = []
    for ann in d.get("annotations", []):
        sub, bbox = ann.get("sub_class"), ann.get("bounding_box")
        if sub not in SUB_TO_YOLO or not bbox or len(bbox) != 4:
            continue
        w, h, x1, y1 = bbox
        # 이미지 밖으로 나간 박스는 잘라냄
        x1, y1 = max(0, x1), max(0, y1)
        w, h = min(w, W - x1), min(h, H - y1)
        if w <= 0 or h <= 0:
            continue
        xc, yc = (x1 + w / 2) / W, (y1 + h / 2) / H
        lines.append(f"{SUB_TO_YOLO[sub]} {xc:.6f} {yc:.6f} {w / W:.6f} {h / H:.6f}")
    return "\n".join(lines) or None


def split_pairs(items: list) -> dict[str, list]:
    """7:2:1 분할 (원 실험과 동일하게 train_test_split 2단계, random_state=42)."""
    _, val_r, test_r = SPLIT_RATIO
    train, rest = train_test_split(items, test_size=val_r + test_r, random_state=SEED, shuffle=True)
    val, test = train_test_split(rest, test_size=test_r / (val_r + test_r), random_state=SEED, shuffle=True)
    return {"train": train, "val": val, "test": test}


def build(method: str, raw_dir: Path = RAW_DIR, workers: int = 8) -> Path:
    out = DATASET_DIR / method
    if out.exists():
        shutil.rmtree(out)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    pairs = list_pairs(raw_dir)
    converted = [(img, lbl) for img, js in pairs if (lbl := json_to_yolo(js))]
    print(f"[변환] 매칭 {len(pairs)}쌍 → 사용 {len(converted)}장 (제외 {len(pairs) - len(converted)})")

    splits = split_pairs(converted)
    preprocess = get_preprocessor(method)

    def save(args):
        split, img_path, label = args
        dst = out / "images" / split / img_path.name
        if method == "baseline":
            shutil.copyfile(img_path, dst)
        else:
            # 원 실험과 동일하게 JPEG 품질 100으로 저장 (재압축 손실 최소화)
            cv2.imwrite(str(dst), preprocess(cv2.imread(str(img_path))),
                        [cv2.IMWRITE_JPEG_QUALITY, 100])
        (out / "labels" / split / f"{img_path.stem}.txt").write_text(label, encoding="utf-8")

    for split, items in splits.items():
        tasks = [(split, img, lbl) for img, lbl in items]
        with ThreadPoolExecutor(workers) as ex:
            list(tqdm(ex.map(save, tasks), total=len(tasks), desc=f"{method}/{split}"))

    # FPS 측정은 '원본 → 전처리 → 추론' 전체 시간을 재기 때문에 원본 경로를 남겨둠
    (out / "test_sources.txt").write_text(
        "\n".join(str(img) for img, _ in splits["test"]), encoding="utf-8")

    data_yaml = out / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": len(CLASS_NAMES), "names": CLASS_NAMES,
    }, sort_keys=False, allow_unicode=True), encoding="utf-8")

    for split in SPLITS:
        n_img = len(list((out / "images" / split).iterdir()))
        n_lbl = len(list((out / "labels" / split).iterdir()))
        print(f"  {split:5s}: 이미지 {n_img:5d} / 라벨 {n_lbl:5d} {'✅' if n_img == n_lbl else '⚠️'}")
    print(f"[완료] {data_yaml}")
    return data_yaml


if __name__ == "__main__":
    from .config import METHODS

    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="baseline", choices=METHODS)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    build(a.method, a.raw_dir, a.workers)
