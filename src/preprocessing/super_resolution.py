"""초해상화 기법 3종 (x2): FSRCNN, ESPCN, VDSR.

모든 함수는 BGR uint8 이미지를 받아 BGR uint8 이미지를 반환한다.
"""
import sys
import types
from functools import lru_cache

import cv2
import numpy as np

from ..config import SR_MODEL_DIR

SR_SCALE = 2


# ---------- 초해상화: FSRCNN / ESPCN (OpenCV dnn_superres, opencv-contrib-python 필요) ----------
SR_WEIGHTS = {
    "fsrcnn": ("fsrcnn", f"FSRCNN_x{SR_SCALE}.pb"),
    "espcn": ("espcn", f"ESPCN_x{SR_SCALE}.pb"),
}


@lru_cache(maxsize=None)
def _sr_model(method: str):
    from cv2 import dnn_superres

    algo, fname = SR_WEIGHTS[method]
    path = SR_MODEL_DIR / fname
    if not path.exists():
        raise FileNotFoundError(f"초해상화 가중치가 없습니다: {path} (README의 '초해상화 가중치' 참고)")
    sr = dnn_superres.DnnSuperResImpl_create()
    sr.readModel(str(path))
    sr.setModel(algo, SR_SCALE)
    return sr


def super_resolution(img: np.ndarray, method: str) -> np.ndarray:
    return _sr_model(method).upsample(img)


# ---------- 초해상화: VDSR (OpenCV dnn_superres가 지원하지 않아 PyTorch로 실행) ----------
VDSR_WEIGHTS = "model_epoch_50.pth"     # https://github.com/twtygqyy/pytorch-vdsr


def _vdsr_net():
    """가중치 파일과 층 이름이 같은 VDSR (입력층 + 중간층 18개 + 출력층, bias 없음)."""
    from torch import nn

    def conv(c_in, c_out):
        return nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.relu = conv(64, 64), nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.conv(x))

    class VDSR(nn.Module):
        def __init__(self):
            super().__init__()
            self.input, self.output = conv(1, 64), conv(64, 1)
            self.residual_layer = nn.Sequential(*[Block() for _ in range(18)])
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return x + self.output(self.residual_layer(self.relu(self.input(x))))

    return VDSR()


def _vdsr_state_dict(path):
    """모델 객체가 통째로 pickle된 체크포인트에서 가중치만 꺼냄."""
    import torch

    # pickle이 원저자의 `vdsr` 모듈을 찾으므로, 읽는 동안만 빈 클래스로 대신한다
    stub = types.ModuleType("vdsr")
    for name in ("Net", "Conv_ReLU_Block"):
        setattr(stub, name, type(name, (torch.nn.Module,), {"__module__": "vdsr"}))
    original = sys.modules.get("vdsr")
    sys.modules["vdsr"] = stub
    try:
        # weights_only=False는 파일 안의 코드를 실행할 수 있음 → 출처가 확실한 파일만 사용할 것
        return torch.load(path, map_location="cpu", weights_only=False)["model"].state_dict()
    finally:
        if original is None:
            del sys.modules["vdsr"]
        else:
            sys.modules["vdsr"] = original


@lru_cache(maxsize=1)
def _vdsr_model():
    import torch

    path = SR_MODEL_DIR / VDSR_WEIGHTS
    if not path.exists():
        raise FileNotFoundError(f"초해상화 가중치가 없습니다: {path} (README의 '초해상화 가중치' 참고)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _vdsr_net()
    # strict=True: 층 이름이 하나라도 다르면 오류 (가중치가 빠진 채 실행되는 것을 방지)
    model.load_state_dict(_vdsr_state_dict(path), strict=True)
    return model.eval().to(device), device


def vdsr(img: np.ndarray) -> np.ndarray:
    """Bicubic으로 확대한 뒤 밝기(Y) 채널만 VDSR로 복원."""
    import torch
    from PIL import Image

    model, device = _vdsr_model()
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    up = pil.resize((pil.width * SR_SCALE, pil.height * SR_SCALE), Image.BICUBIC)
    y, cb, cr = up.convert("YCbCr").split()

    x = torch.from_numpy(np.array(y, dtype=np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        out = model(x).clamp(0.0, 1.0)
    y_sr = Image.fromarray((out.squeeze().cpu().numpy() * 255.0).round().astype(np.uint8))

    rgb = Image.merge("YCbCr", (y_sr, cb, cr)).convert("RGB")
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
