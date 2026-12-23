"""Inspect a student checkpoint and optionally export the deployed graph to ONNX.

    python -m distill.export experiments/<id>/best.pth                    # prints config, params, input size, feat dim, metrics
    python -m distill.export experiments/<id>/best.pth --onnx out.onnx    # + ONNX of Student.encode

The ONNX graph is Student.encode: ImageNet normalisation, (resize), backbone, pooling, BN neck; outputs the feat_dim feature
(not L2-normalised); training heads are not in it; batch is dynamic. Two input modes:
  --input teacher  (default) float32 (N, 3, 256, 256), RGB, 0..255 = the encoders.student path after its PIL resize, with the
                   bicubic antialias resize to student_input INSIDE the graph (needs the torch.export exporter, dynamo=True,
                   which needs `onnxscript`, and a runtime that supports Resize antialias, opset 18)
  --input student  float32 (N, 3, H_s, W_s): no resize in the graph, the caller resizes (opset 17, legacy exporter; the most portable)
The PIL resize of the crop to 256x256 is never in the graph. Needs the `onnx` package (pip install onnx). Neither mode could be run
in this repository (onnx / onnxscript / onnxruntime are not installed here): treat the export as untested until checked on the server
(compare onnxruntime output with Student.encode).
"""
from __future__ import annotations

import argparse
import json

import torch
from torch import nn

from .data import TEACHER_SIZE
from .models import count_params, load_student


def inspect(path) -> dict:
    model, ckpt = load_student(path)
    cfg = model.student_config
    return {"checkpoint": str(path), "epoch": ckpt["epoch"], "student_config": cfg, "backbone": cfg["backbone"], "input_size": cfg["student_input"],
            "teacher_input": list(TEACHER_SIZE), "feat_dim": model.feat_dim, "params": count_params(model), "metrics": ckpt["metrics"]}


class _Deploy(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, x):
        return self.student.encode(x)


def export_onnx(path, onnx_path, input_mode: str = "teacher", opset: int | None = None) -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise ImportError("ONNX export needs the 'onnx' package (pip install onnx); it is not installed") from exc
    model, _ = load_student(path)
    if input_mode not in ("teacher", "student"):
        raise ValueError(f"input_mode must be teacher | student, got {input_mode!r}")
    size = TEACHER_SIZE if input_mode == "teacher" else tuple(model.student_config["student_input"])
    dynamo = input_mode == "teacher"  # the antialiased resize is only exportable by the torch.export exporter
    torch.onnx.export(_Deploy(model).eval(), (torch.zeros(1, 3, *size),), str(onnx_path), input_names=["images"], output_names=["feat"],
                      opset_version=opset or (18 if dynamo else 17), dynamic_axes={"images": {0: "batch"}, "feat": {0: "batch"}}, dynamo=dynamo)
    onnx.checker.check_model(str(onnx_path))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m distill.export", description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--onnx", help="write the deploy graph to this path")
    ap.add_argument("--input", choices=("teacher", "student"), default="teacher", help="graph input size: 256x256 with the resize inside, or student_input")
    ap.add_argument("--opset", type=int, help="default 18 (teacher input) / 17 (student input)")
    args = ap.parse_args(argv)
    info = inspect(args.checkpoint)
    print(json.dumps(info, indent=2))
    if args.onnx:
        export_onnx(args.checkpoint, args.onnx, args.input, args.opset)
        print(f"onnx written: {args.onnx}")
    return info


if __name__ == "__main__":
    main()
