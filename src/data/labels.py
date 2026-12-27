"""AI Hub 원본 읽기: 이미지-JSON 매칭, YOLO 라벨 변환."""
import json
from pathlib import Path

from ..config import MIN_H, MIN_W, SUB_TO_YOLO, TIMES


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
