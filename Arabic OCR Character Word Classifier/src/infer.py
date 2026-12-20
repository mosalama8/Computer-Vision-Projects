"""Turn a trained checkpoint into a classifier callable: (N, 32, 32) float32 -> (N, classes) probabilities."""
from __future__ import annotations

import numpy as np


class TorchClassifier:
    def __init__(self, checkpoint: str, device: str = "cpu"):
        import torch
        from .models import build_model
        self.torch = torch
        ck = torch.load(checkpoint, map_location="cpu")
        self.letters = ck["letters"]
        self.model = build_model(ck["model"], len(self.letters), ck.get("mode", "finetune"), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    def __call__(self, X: np.ndarray, batch: int = 256) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).float().unsqueeze(1).to(self.device)
                out.append(torch.softmax(self.model(xb), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.letters)))
