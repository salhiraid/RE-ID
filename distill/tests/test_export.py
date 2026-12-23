from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from distill import export
from distill.models import build_student, save_student


def _ckpt(tmp) -> Path:
    path = Path(tmp) / "s.pth"
    model = build_student({"backbone": "osnet_x0_25", "student_input": [64, 32], "num_classes": 10, "teacher_dim": 16})
    save_student(path, model, epoch=3, metrics={"mAP": 0.5})
    return path


class ExportTests(unittest.TestCase):
    def test_inspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = export.inspect(_ckpt(tmp))
            self.assertEqual((info["epoch"], info["input_size"], info["feat_dim"], info["backbone"]), (3, [64, 32], 128, "osnet_x0_25"))
            self.assertEqual(info["metrics"], {"mAP": 0.5})
            self.assertLess(info["params"]["deploy"], info["params"]["total"])
            out = export.main([str(_ckpt(tmp))])  # the CLI prints json
            self.assertEqual(out["feat_dim"], 128)

    def test_onnx_without_the_package_is_a_clear_error(self):
        if importlib.util.find_spec("onnx"):
            self.skipTest("onnx is installed")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ImportError) as ctx:
                export.export_onnx(_ckpt(tmp), Path(tmp) / "m.onnx")
            self.assertIn("onnx", str(ctx.exception))

    @unittest.skipUnless(importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"), "onnx / onnxruntime are not installed")
    def test_onnx_matches_torch_with_dynamic_batch(self):
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as tmp:
            path = _ckpt(tmp)
            model = export.load_student(path)[0]
            for mode, size in (("student", (64, 32)), ("teacher", (256, 256))):
                export.export_onnx(path, Path(tmp) / f"{mode}.onnx", mode)
                sess = ort.InferenceSession(str(Path(tmp) / f"{mode}.onnx"))
                for n in (1, 3):
                    x = torch.rand(n, 3, *size) * 255
                    got = sess.run(None, {"images": x.numpy()})[0]
                    with torch.no_grad():
                        self.assertTrue(np.allclose(got, model.encode(x).numpy(), atol=1e-3), (mode, n))


if __name__ == "__main__":
    unittest.main()
