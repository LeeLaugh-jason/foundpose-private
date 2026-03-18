#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np
import torch
import onnxruntime as ort

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils import feature_util  # noqa: E402


def tensor_stats(name: str, x: np.ndarray):
    print(
        f"{name}: shape={x.shape}, dtype={x.dtype}, "
        f"min={x.min():.6f}, max={x.max():.6f}, "
        f"mean={x.mean():.6f}, std={x.std():.6f}"
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
    if denom == 0:
        return 0.0
    return float(np.dot(a_flat, b_flat) / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--model-name", default="dinov2_vitl14")
    parser.add_argument("--height", type=int, default=420)
    parser.add_argument("--width", type=int, default=420)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-input", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 用随机输入先做最小一致性验证
    x = torch.randn(1, 3, args.height, args.width, dtype=torch.float32)

    if args.save_input:
        np.save(args.save_input, x.numpy())
        print(f"[OK] saved input to {args.save_input}")

    # PyTorch extractor
    torch_extractor = feature_util.make_feature_extractor(
        model_name=args.model_name,
        backend="torch",
        om_path=None,
    )
    torch_extractor.eval()

    with torch.no_grad():
        torch_out = torch_extractor(x)["feature_maps"].cpu().numpy()

    # ONNX extractor
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(
        output_names=["feature_maps"],
        input_feed={"images": x.cpu().numpy()},
    )[0]

    # 打印统计
    tensor_stats("input", x.numpy())
    tensor_stats("torch_out", torch_out)
    tensor_stats("onnx_out", onnx_out)

    # 差异
    abs_diff = np.abs(torch_out - onnx_out)
    print(f"max abs diff:  {abs_diff.max():.8f}")
    print(f"mean abs diff: {abs_diff.mean():.8f}")
    print(f"cosine sim:    {cosine_similarity(torch_out, onnx_out):.8f}")

    # 额外断言
    if torch_out.shape != onnx_out.shape:
        print("[ERR] output shapes mismatch")
        sys.exit(1)

    print("[OK] torch vs onnx extractor comparison done")


if __name__ == "__main__":
    main()