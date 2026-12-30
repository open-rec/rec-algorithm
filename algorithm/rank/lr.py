import torch
import torch.nn as nn

from algorithm.rank.dataset import EventDataSet
from algorithm.rank.torch_model import TRAINING_SEED, TorchRecModel, seeded_model

# Preserve imports used by existing training scripts.
__all__ = ["LRModel", "LRRecModel", "EventDataSet", "TRAINING_SEED", "seeded_model"]

MODEL_FILENAME = "lr.pth"
FEATURE_FILENAME = "lr.features.json"


class LRModel(nn.Module):
    def __init__(self, dim=10):
        super().__init__()
        self.dim = dim
        self.linear = nn.Linear(in_features=dim, out_features=1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))


class LRRecModel(TorchRecModel):
    family = "lr"

    def _build_model(self, dim, state=None):
        return LRModel(dim=dim)
