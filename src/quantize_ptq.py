"""Stage 4 - INT8 post-training quantization (no retraining).

Produces two INT8 artifacts from the trained FP32 model:
  1. dynamic PTQ (PyTorch)   -> models/<ds>_int8_dynamic.pt
  2. static  PTQ (ONNX RT)   -> models/<ds>_int8.onnx   (calibrated)

Usage:
    python -m src.quantize_ptq --dataset hdfs
"""
import argparse
import json

import numpy as np
import torch

import config as C
from src.dataset import load_splits
from src.model import LogTransformer

MODELS = C.ROOT / "models"


def dynamic_ptq(dataset, vocab):
    model = LogTransformer(vocab)
    model.load_state_dict(torch.load(MODELS / f"{dataset}_fp32.pt"))
    model.eval()
    q = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save(q.state_dict(), MODELS / f"{dataset}_int8_dynamic.pt")
    print(f"[ptq] dynamic INT8 -> {MODELS / (dataset + '_int8_dynamic.pt')}")


def static_ptq_onnx(dataset, vocab, calib):
    from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType

    model = LogTransformer(vocab)
    model.load_state_dict(torch.load(MODELS / f"{dataset}_fp32.pt"))
    model.eval()
    fp32_onnx = MODELS / f"{dataset}_fp32.onnx"
    dummy = torch.zeros(1, C.WINDOW_LEN, dtype=torch.long)
    kw = dict(input_names=["x"], output_names=["logits"],
              dynamic_axes={"x": {0: "batch"}}, opset_version=17)
    try:
        # torch>=2.9 defaults to the dynamo exporter (needs onnxscript); force
        # the legacy TorchScript exporter, which has no extra dependency.
        torch.onnx.export(model, dummy, str(fp32_onnx), dynamo=False, **kw)
    except TypeError:
        # older torch has no `dynamo` kwarg and already uses the legacy exporter
        torch.onnx.export(model, dummy, str(fp32_onnx), **kw)

    class Reader(CalibrationDataReader):
        def __init__(self, data):
            self.it = iter([{"x": d} for d in data])
        def get_next(self):
            return next(self.it, None)

    cal = [calib[i:i+1].astype(np.int64) for i in range(min(200, len(calib)))]
    int8_onnx = MODELS / f"{dataset}_int8.onnx"
    quantize_static(str(fp32_onnx), str(int8_onnx),
                    calibration_data_reader=Reader(cal),
                    weight_type=QuantType.QInt8)
    print(f"[ptq] static INT8 (ONNX) -> {int8_onnx}")


def main(dataset):
    meta = json.load(open(MODELS / f"{dataset}_meta.json"))
    vocab = meta["vocab"]
    tr, _, _, _ = load_splits(dataset)
    dynamic_ptq(dataset, vocab)
    static_ptq_onnx(dataset, vocab, tr.X.numpy())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(C.DATASETS))
    main(ap.parse_args().dataset)
