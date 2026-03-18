#!/usr/bin/env python3
import argparse
import os
import sys

import torch

# 确保能 import 到项目代码
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils import feature_util  # noqa: E402


class FoundPoseExtractorONNX(torch.nn.Module):
    """
    只导出 FoundPose 里实际需要的 feature_maps。
    输出 shape: [B, C, Hf, Wf]
    """
    def __init__(self, model_name: str):
        super().__init__()
        self.extractor = feature_util.make_feature_extractor(
            model_name=model_name,
            backend="torch",
            om_path=None,
        )
        self.extractor.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.extractor(x)
        feature_maps = out["feature_maps"]
        # return feature_maps
        # 先显式 contiguous，再 flatten，避免后续依赖 4D 输出格式
        feature_flat = feature_maps.contiguous().flatten(1)
        return feature_flat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="dinov2_vitl14")
    parser.add_argument("--height", type=int, default=420)
    parser.add_argument("--width", type=int, default=420)
    parser.add_argument("--output", default="dinov2_featuremap_420.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()

    model = FoundPoseExtractorONNX(args.model_name).eval()

    dummy = torch.randn(1, 3, args.height, args.width, dtype=torch.float32)

    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {
            "images": {0: "batch", 2: "height", 3: "width"},
            "feature_maps": {0: "batch", 2: "feat_h", 3: "feat_w"},
        }

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            args.output,
            input_names=["images"],
            output_names=["feature_maps"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
        )

    print(f"[OK] exported ONNX to: {args.output}")


if __name__ == "__main__":
    main()