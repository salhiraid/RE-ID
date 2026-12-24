"""Generators for `synth`: function(image BGR, turn in degrees, azimuth or None) -> BGR image of the same vehicle, turned, or None.

qwen_edit   Qwen-Image-Edit-2511 with the camera-angle LoRA of fal, both Apache 2.0. It draws the turned vehicle directly, without a 3D model, so details can
            change: use synth.check_views: true and look at the sheets. Not run yet: it needs a large GPU.

    pip install diffusers transformers accelerate
    export GEN_MODEL=Qwen/Qwen-Image-Edit-2511 GEN_LORA=fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA      # or local folders
    python -m internal_dataset synth --config <yaml> --set synth.generator=internal_dataset.generators:qwen_edit --set synth.turns='[-45, 45]' --set synth.check_views=true

A tool that makes a 3D model of the photo (3D-LENS and 3D-VITAL work this way) needs no code here: render the turned views into a folder and use
synth.generator=folder:<dir> with <dir>/<image name without .jpg>/<turn>.png, for example +30.png and -30.png.
"""
from __future__ import annotations

import functools
import os

import cv2
import numpy as np

# Names of the LoRA for the side the camera sees, in steps of 45 degrees. Its angles grow towards the right side of the object, ours towards the left side.
# It was trained on renders of all kinds of objects: check on a few images that it means the vehicle's own left and right (synth.check_views does).
SIDES = ("front view", "front-left quarter view", "left side view", "back-left quarter view", "back view", "back-right quarter view", "right side view",
         "front-right quarter view")
CANVAS = 768


def prompt(azimuth: float) -> str:
    return f"<sks> {SIDES[round(azimuth / 45) % 8]} {os.environ.get('GEN_ELEVATION', 'elevated shot')} medium shot"


@functools.lru_cache(1)
def _pipe():
    import torch
    from diffusers import QwenImageEditPlusPipeline

    pipe = QwenImageEditPlusPipeline.from_pretrained(os.environ.get("GEN_MODEL", "Qwen/Qwen-Image-Edit-2511"), torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(os.environ.get("GEN_LORA", "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"), adapter_name="angles")
    pipe.set_adapters(["angles"], adapter_weights=[0.9])
    return pipe.to(os.environ.get("GEN_DEVICE", "cuda"))


def qwen_edit(image: np.ndarray, turn: float, azimuth: float | None):
    if azimuth is None:
        return None  # the LoRA is told the side to show, not how far to turn
    if turn % 45:
        raise SystemExit(f"qwen_edit turns in steps of 45 degrees, got {turn}: set synth.turns to [-45, 45]")
    import torch
    from PIL import Image

    h, w = image.shape[:2]
    s = 0.8 * CANVAS / max(h, w)
    small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y, x = (CANVAS - small.shape[0]) // 2, (CANVAS - small.shape[1]) // 2
    canvas = np.full((CANVAS, CANVAS, 3), 255, np.uint8)  # a plain border, which cut_out removes from the result
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    out = _pipe()(image=[Image.fromarray(canvas[:, :, ::-1])], prompt=prompt(azimuth + turn), negative_prompt=" ", height=CANVAS, width=CANVAS,
                  num_inference_steps=int(os.environ.get("GEN_STEPS", 40)), generator=torch.Generator("cpu").manual_seed(0)).images[0]
    return np.asarray(out.convert("RGB"))[:, :, ::-1].copy()
