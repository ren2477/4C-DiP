"""Numerically audit the eight-color affine determinant identity by dtype."""

# Digital-Jacobian stencil provenance: adapted from Digital Diffeomorphism
# by Yihao Liu, frozen at upstream commit
# da59e2dcdbc1024aa3161b4db18f071a0e6cb699 (GPL-3.0).
# The upstream implementation and author notices are retained in
# fourcdip._vendor.digital_diffeomorphism; see THIRD_PARTY_NOTICES.md.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).absolute().parents[2]
DIGITAL_KEYS = ["+++", "++-", "+-+", "+--", "j1*", "j2*", "-++", "-+-", "--+", "---"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=14)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument(
        "--output_dir",
        default="out/paper_rescue_audit/colored_affinity_precision",
    )
    return parser.parse_args()


def kernels(dtype: torch.dtype) -> dict[str, torch.Tensor]:
    kwargs = {"dtype": dtype, "device": "cpu"}
    result = {
        "D0x": torch.tensor([-0.5, 0.0, 0.5], **kwargs).view(1, 1, 3, 1, 1),
        "D+x": torch.tensor([0.0, -1.0, 1.0], **kwargs).view(1, 1, 3, 1, 1),
        "D-x": torch.tensor([-1.0, 1.0, 0.0], **kwargs).view(1, 1, 3, 1, 1),
        "D0y": torch.tensor([-0.5, 0.0, 0.5], **kwargs).view(1, 1, 1, 3, 1),
        "D+y": torch.tensor([0.0, -1.0, 1.0], **kwargs).view(1, 1, 1, 3, 1),
        "D-y": torch.tensor([-1.0, 1.0, 0.0], **kwargs).view(1, 1, 1, 3, 1),
        "D0z": torch.tensor([-0.5, 0.0, 0.5], **kwargs).view(1, 1, 1, 1, 3),
        "D+z": torch.tensor([0.0, -1.0, 1.0], **kwargs).view(1, 1, 1, 1, 3),
        "D-z": torch.tensor([-1.0, 1.0, 0.0], **kwargs).view(1, 1, 1, 1, 3),
    }
    first = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]], **kwargs
    )
    second = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], **kwargs
    )
    for suffix, shape in [
        ("xy", (1, 1, 3, 3, 1)),
        ("xz", (1, 1, 3, 1, 3)),
        ("yz", (1, 1, 1, 3, 3)),
    ]:
        result[f"1*{suffix}"] = first.reshape(shape)
        result[f"2*{suffix}"] = second.reshape(shape)
    return result


def determinants(field: torch.Tensor) -> dict[str, torch.Tensor]:
    _, _, height, width, depth = field.shape
    padded = F.pad(field, (1, 1, 1, 1, 1, 1), mode="replicate")
    coordinates = torch.meshgrid(
        torch.arange(-1, height + 1, dtype=field.dtype),
        torch.arange(-1, width + 1, dtype=field.dtype),
        torch.arange(-1, depth + 1, dtype=field.dtype),
        indexing="ij",
    )
    transformation = padded + torch.stack(coordinates, dim=0).unsqueeze(0)
    kernel = kernels(field.dtype)
    weights = {
        "x": torch.cat([kernel[key] for key in ["D0x", "D+x", "D-x"]] * 3),
        "y": torch.cat([kernel[key] for key in ["D0y", "D+y", "D-y"]] * 3),
        "z": torch.cat([kernel[key] for key in ["D0z", "D+z", "D-z"]] * 3),
        "*xy": torch.cat([kernel[key] for key in ["1*xy", "2*xy"]] * 3),
        "*xz": torch.cat([kernel[key] for key in ["1*xz", "2*xz"]] * 3),
        "*yz": torch.cat([kernel[key] for key in ["1*yz", "2*yz"]] * 3),
    }
    partials = {
        "x": F.conv3d(transformation, weights["x"], groups=3)[:, :, :, 1:-1, 1:-1],
        "y": F.conv3d(transformation, weights["y"], groups=3)[:, :, 1:-1, :, 1:-1],
        "z": F.conv3d(transformation, weights["z"], groups=3)[:, :, 1:-1, 1:-1, :],
        "*xy": F.conv3d(transformation, weights["*xy"], groups=3)[:, :, :, :, 1:-1],
        "*xz": F.conv3d(transformation, weights["*xz"], groups=3)[:, :, :, 1:-1, :],
        "*yz": F.conv3d(transformation, weights["*yz"], groups=3)[:, :, 1:-1, :, :],
    }

    def det(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        matrix = torch.stack((x, y, z), dim=-1).permute(0, 2, 3, 4, 1, 5)
        return torch.linalg.det(matrix)[0]

    return {
        "+++": det(partials["x"][:, 1::3], partials["y"][:, 1::3], partials["z"][:, 1::3]),
        "++-": det(partials["x"][:, 1::3], partials["y"][:, 1::3], partials["z"][:, 2::3]),
        "+-+": det(partials["x"][:, 1::3], partials["y"][:, 2::3], partials["z"][:, 1::3]),
        "+--": det(partials["x"][:, 1::3], partials["y"][:, 2::3], partials["z"][:, 2::3]),
        "-++": det(partials["x"][:, 2::3], partials["y"][:, 1::3], partials["z"][:, 1::3]),
        "-+-": det(partials["x"][:, 2::3], partials["y"][:, 1::3], partials["z"][:, 2::3]),
        "--+": det(partials["x"][:, 2::3], partials["y"][:, 2::3], partials["z"][:, 1::3]),
        "---": det(partials["x"][:, 2::3], partials["y"][:, 2::3], partials["z"][:, 2::3]),
        "j1*": det(partials["*xy"][:, 0::2], partials["*xz"][:, 0::2], partials["*yz"][:, 0::2]),
        "j2*": det(partials["*xy"][:, 1::2], partials["*yz"][:, 1::2], partials["*xz"][:, 1::2]),
    }


def audit_dtype(size: int, seed: int, dtype: torch.dtype) -> dict:
    generator = torch.Generator().manual_seed(seed)
    base = 0.2 * torch.randn((1, 3, size, size, size), generator=generator, dtype=dtype)
    direction = 0.3 * torch.randn(base.shape, generator=generator, dtype=dtype)
    z, y, x = torch.meshgrid(
        torch.arange(size), torch.arange(size), torch.arange(size), indexing="ij"
    )
    colors = 4 * z.remainder(2) + 2 * y.remainder(2) + x.remainder(2)
    records = []
    for color in range(8):
        mask = (colors == color)[None, None]
        mask[..., [0, -1], :, :] = False
        mask[..., :, [0, -1], :] = False
        mask[..., :, :, [0, -1]] = False
        endpoint = base + direction * mask
        start_det = determinants(base)
        end_det = determinants(endpoint)
        midpoint_det = determinants(0.5 * (base + endpoint))
        per_stencil = {}
        for key in DIGITAL_KEYS:
            interior = (slice(1, -1), slice(1, -1), slice(1, -1))
            error = midpoint_det[key][interior] - 0.5 * (
                start_det[key][interior] + end_det[key][interior]
            )
            scale = torch.maximum(
                start_det[key][interior].abs(), end_det[key][interior].abs()
            ).max()
            per_stencil[key] = {
                "max_abs_error": float(error.abs().max()),
                "max_relative_error": float(error.abs().max() / scale.clamp_min(torch.finfo(dtype).tiny)),
            }
        records.append({"color": color, "per_stencil": per_stencil})
    return {
        "dtype": str(dtype),
        "maximum_absolute_error": max(
            item["max_abs_error"]
            for record in records
            for item in record["per_stencil"].values()
        ),
        "maximum_relative_error": max(
            item["max_relative_error"]
            for record in records
            for item in record["per_stencil"].values()
        ),
        "records": records,
    }


def main() -> None:
    args = parse_args()
    results = [
        audit_dtype(args.size, args.seed, torch.float32),
        audit_dtype(args.size, args.seed, torch.float64),
    ]
    report = {
        "protocol": {
            "identity": "D((u+v)/2) = (D(u)+D(v))/2 for one parity color",
            "boundary": "one-voxel boundary excluded",
            "size": args.size,
            "seed": args.seed,
        },
        "results": results,
    }
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "statistical_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({"protocol": report["protocol"], "results": [
        {key: value for key, value in result.items() if key != "records"}
        for result in results
    ]}, indent=2))


if __name__ == "__main__":
    main()
