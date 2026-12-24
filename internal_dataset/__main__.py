"""python -m internal_dataset build | describe | ask | synth | calibrate | probe  (docs/INTERNAL_DATASET.md, loose photos: docs/IMAGE_DATASET.md)"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

DEFAULTS = Path(__file__).resolve().parents[1] / "configs" / "internal_dataset.yaml"


def load_config(path, sets=()) -> dict:
    """The file over the defaults (configs/internal_dataset.yaml), then --set a.b=value. Unknown keys stop the run."""
    base = yaml.safe_load(DEFAULTS.read_text(encoding="utf-8"))
    user = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    def merge(a, b, where=""):
        for k, v in b.items():
            if k not in a:
                raise SystemExit(f"unknown config key {where + k!r}; allowed: {sorted(a)}")
            if isinstance(a[k], dict):
                if not isinstance(v, dict):
                    raise SystemExit(f"config key {where + k!r} must be a mapping")
                merge(a[k], v, f"{where}{k}.")
            else:
                a[k] = v

    merge(base, user)
    for item in sets:
        key, eq, value = item.partition("=")
        if not eq:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        node = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            node = {part: node}
        merge(base, node)
    return base


def run_probe(a) -> dict:
    """Fit colour and type classifiers on the encoder features of VeRi's labelled vehicles; compare with the pixel rule."""
    import cv2

    from . import attributes as A
    from .build import load_encoder
    from .groups import unit

    root = Path(a.veri)
    labels = read = A.read_veri_labels(root / "train_label.xml")
    names = sorted(n for n in labels if (root / "image_train" / n).is_file())
    if not names:
        raise SystemExit(f"{root}: no image of train_label.xml is in image_train ({len(read)} labels)")
    keep = np.linspace(0, len(names) - 1, min(a.n, len(names))).round().astype(int)
    names, encode, feats, rule = [names[i] for i in keep], load_encoder(a.encoder), [], []
    for i in range(0, len(names), a.batch):
        imgs = [cv2.imread(str(root / "image_train" / n)) for n in names[i:i + a.batch]]
        feats.append(np.asarray(encode(imgs), np.float32))
        rule += [int(A.pixel_colour(im).argmax()) for im in imgs]
    p = A.fit_probe(unit(np.concatenate(feats)), *zip(*(labels[n] for n in names)))
    rule, true, test = np.array(rule), p["colour_true"], p["test"]
    report = {"images": len(names), "colour_accuracy": round(p["colour_accuracy"], 4), "type_accuracy": round(p["type_accuracy"], 4),
              "pixel_rule_colour_accuracy": round(float((rule[test] == true[test]).mean()), 4),
              "pixel_rule_recall": {c: round(float((rule[true == k] == k).mean()), 3) for k, c in enumerate(A.COLOURS) if (true == k).any()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, colour=p["colour"], type=p["type"])
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m internal_dataset", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the training set")
    c = sub.add_parser("calibrate", help="on annotated crops: thresholds and view estimator for the image-only mode")
    d = sub.add_parser("describe", help="make, model, years, colour and side of every image, from a vision-language model on your machine")
    q = sub.add_parser("ask", help="loose photos: write the next page of questions for a person")
    y = sub.add_parser("synth", help="add generated views to a finished set, checked one by one")
    for p in (b, c, d, q, y):
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    c.add_argument("--out", required=True, type=Path, help="calibration .npz")
    p = sub.add_parser("probe", help="colour / type classifier from the VeRi labels")
    p.add_argument("--veri", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--encoder", default="encoders.fastreid:encode")
    p.add_argument("--n", type=int, default=12000, help="images used")
    p.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    if a.cmd == "probe":
        report = run_probe(a)
    else:
        from . import build as B

        cfg = load_config(a.config, a.set)
        if a.cmd == "synth":
            from .synth import synth

            report = synth(cfg)
        else:
            report = B.calibrate(cfg, a.out) if a.cmd == "calibrate" else {"build": B.build, "describe": B.describe_images, "ask": B.ask}[a.cmd](cfg)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
