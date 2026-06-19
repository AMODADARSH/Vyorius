#!/usr/bin/env python3
"""Export a trained PyTorch IK model to ONNX format.

Usage:
    python export_onnx.py                          # default paths
    python export_onnx.py --checkpoint models/best_model.pth --out models/ik_model.onnx
"""

import torch
import torch.nn as nn
import argparse
import numpy as np
import os

# Must match train_model.py
class IKNet(nn.Module):
    def __init__(self, hidden=(512, 512, 256, 128), dropout=0.05):
        super().__init__()
        layers = []
        in_sz = 3
        for h in hidden:
            layers += [nn.Linear(in_sz, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            in_sz = h
        layers.append(nn.Linear(in_sz, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def export(checkpoint_path="models/best_model.pth",
           onnx_path="models/ik_model.onnx"):
    model = IKNet()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    dummy = torch.randn(1, 3)

    torch.onnx.export(
        model, dummy, onnx_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["position"],
        output_names=["joint_angles"],
        dynamic_axes={
            "position":     {0: "batch_size"},
            "joint_angles": {0: "batch_size"},
        },
    )
    import onnx
    onnx_model = onnx.load(onnx_path)
    if onnx_model.ir_version > 9:
        onnx_model.ir_version = 9
        onnx.save(onnx_model, onnx_path)
    print(f"Exported ONNX model -> {onnx_path} (IR {onnx_model.ir_version})")

    # ── Validate ONNX matches PyTorch ────────────────────────────────────
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path)
    test_inputs = np.random.randn(10, 3).astype(np.float32)

    pt_out  = model(torch.from_numpy(test_inputs)).detach().numpy()
    ort_out = sess.run(None, {"position": test_inputs})[0]

    diff = np.abs(pt_out - ort_out).max()
    print(f"Max PyTorch↔ONNX difference: {diff:.2e}")
    assert diff < 1e-5, f"ONNX validation failed (diff={diff})"
    print("ONNX validation PASSED ✓")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/best_model.pth")
    parser.add_argument("--out",        default="models/ik_model.onnx")
    args = parser.parse_args()
    export(args.checkpoint, args.out)
