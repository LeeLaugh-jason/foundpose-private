# scripts/compare_torch_om_extractor.py
import argparse
import numpy as np
import torch

from utils import feature_util


def tensor_stats(name: str, x: np.ndarray):
    print(
        f"{name}: shape={x.shape}, dtype={x.dtype}, "
        f"min={x.min():.6f}, max={x.max():.6f}, "
        f"mean={x.mean():.6f}, std={x.std():.6f}"
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--om", required=True)
    parser.add_argument("--model-name", default="dinov2_vitl14")
    parser.add_argument("--height", type=int, default=420)
    parser.add_argument("--width", type=int, default=420)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x = torch.randn(1, 3, args.height, args.width, dtype=torch.float32)

    torch_extractor = feature_util.make_feature_extractor(
        model_name=args.model_name,
        backend="torch",
        om_path=None,
    )
    torch_extractor.eval()

    om_extractor = feature_util.make_feature_extractor(
        model_name=args.model_name,
        backend="ascend_om",
        om_path=args.om,
    )
    om_extractor.eval()

    with torch.no_grad():
        torch_out = torch_extractor(x)["feature_maps"].cpu().numpy()

    om_out = om_extractor(x)["feature_maps"].cpu().numpy()

    tensor_stats("torch_out", torch_out)
    tensor_stats("om_out", om_out)

    abs_diff = np.abs(torch_out - om_out)
    print(f"max abs diff:  {abs_diff.max():.8f}")
    print(f"mean abs diff: {abs_diff.mean():.8f}")
    print(f"cosine sim:    {cosine_similarity(torch_out, om_out):.8f}")


if __name__ == "__main__":
    main()