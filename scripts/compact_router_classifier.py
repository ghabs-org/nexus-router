#!/usr/bin/env python3
"""Store the classifier's weights in 8 bits, so it needs about half the memory and CPU.

Weights are scaled in blocks of 32. Converting the activations and the embedding table to
8 bits as well makes a smaller file, but got 71 of 109 held-out messages right instead of 86.

    python scripts/compact_router_classifier.py SOURCE_DIR TARGET_DIR

SOURCE_DIR and TARGET_DIR may be the same. Evaluate the result with
scripts/eval_router_classifier.py before using it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

COMPACT_OP = "MatMulNBits"


def compact(source: Path, target: Path) -> dict:
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    model = onnx.load(str(source / "model.onnx"))
    before = (source / "model.onnx").stat().st_size
    already = any(node.op_type == COMPACT_OP for node in model.graph.node)
    if not already:
        quantizer = MatMulNBitsQuantizer(model, bits=8, block_size=32, is_symmetric=True, accuracy_level=4)
        quantizer.process()
        model = quantizer.model.model
        if not any(node.op_type == COMPACT_OP for node in model.graph.node):
            raise RuntimeError("the model has no weights that can be compacted")
    target.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if source != target and item.is_file() and item.name != "model.onnx":
            shutil.copy2(item, target / item.name)
    # Never leave a half-written model.onnx behind.
    partial = target / "model.onnx.partial"
    onnx.save(model, str(partial))
    os.replace(partial, target / "model.onnx")
    return {"status": "already compact" if already else "compacted", "bytes_before": before,
            "bytes_after": (target / "model.onnx").stat().st_size, "onnx_dir": str(target)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(compact(args.source.resolve(), args.target.resolve()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
