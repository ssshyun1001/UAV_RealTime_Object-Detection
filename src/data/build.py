"""AI Hub JSON → YOLO 데이터셋 생성 (+ 전처리 적용).

    python -m src.data.build --method gamma

결과: datasets/<method>/{images,labels}/{train,val,test}, data.yaml, test_sources.txt
"""
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import yaml
from tqdm import tqdm

from ..config import CLASS_NAMES, DATASET_DIR, JPEG_QUALITY, METHODS, RAW_DIR, SR_METHODS
from ..preprocessing import get_preprocessor
from .labels import json_to_yolo, list_pairs
from .split import SPLITS, TEST_SOURCES, split_pairs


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
    if method in SR_METHODS:
        workers = 1     # SR 모델 하나를 여러 스레드가 동시에 쓰면 안전하지 않음

    def save(args):
        split, img_path, label = args
        dst = out / "images" / split / img_path.name
        if method == "baseline":
            shutil.copyfile(img_path, dst)
        else:
            cv2.imwrite(str(dst), preprocess(cv2.imread(str(img_path))),
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY[method]])
        (out / "labels" / split / f"{img_path.stem}.txt").write_text(label, encoding="utf-8")

    for split, items in splits.items():
        tasks = [(split, img, lbl) for img, lbl in items]
        with ThreadPoolExecutor(workers) as ex:
            list(tqdm(ex.map(save, tasks), total=len(tasks), desc=f"{method}/{split}"))

    # FPS 측정은 '원본 → 전처리 → 추론' 전체 시간을 재기 때문에 원본 경로를 남겨둠
    (out / TEST_SOURCES).write_text(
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="baseline", choices=METHODS)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    build(a.method, a.raw_dir, a.workers)
