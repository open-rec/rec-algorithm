import torch
import torch.nn as nn

from algorithm.rank.torch_model import TorchRecModel
from algorithm.utils.file_util import DEFAULT_SCENE


MODEL_FILENAME = "fm.pth"
FEATURE_FILENAME = "fm.features.json"


class FMModel(nn.Module):
    """Second-order factorization machine over the shared, flattened FeatureSpace vector."""

    def __init__(self, dim=10, factor_dim=8):
        super().__init__()
        if factor_dim < 1:
            raise ValueError("factor_dim must be positive")
        self.dim = dim
        self.factor_dim = factor_dim
        self.linear = nn.Linear(in_features=dim, out_features=1)
        self.factors = nn.Parameter(torch.empty(dim, factor_dim))
        nn.init.xavier_uniform_(self.factors)

    def forward(self, x):
        linear = self.linear(x)
        # 1/2 * sum_f((sum_i v_if*x_i)^2 - sum_i(v_if*x_i)^2), calculated without
        # materialising every feature pair. This works for both sparse one-hot and numeric inputs.
        projected = torch.matmul(x, self.factors)
        squared_projected = projected.pow(2)
        projected_squared = torch.matmul(x.pow(2), self.factors.pow(2))
        interactions = .5 * (squared_projected - projected_squared).sum(dim=1, keepdim=True)
        return torch.sigmoid(linear + interactions)


class FMRecModel(TorchRecModel):
    family = "fm"

    def __init__(self, user_feature=None, item_feature=None, events=None, feature_space=None,
                 scene=DEFAULT_SCENE, model_file=None, feature_file=None, factor_dim=8,
                 target_type="item", sample_users=None, sample_items=None,
                 sample_sessions=None, sample_contexts=None, sample_interactions=None,
                 validation_ratio=.2):
        self.factor_dim = factor_dim
        super().__init__(user_feature=user_feature, item_feature=item_feature, events=events,
                         feature_space=feature_space, scene=scene, model_file=model_file,
                         feature_file=feature_file, model_type="fm", target_type=target_type,
                         sample_users=sample_users, sample_items=sample_items,
                         sample_sessions=sample_sessions, sample_contexts=sample_contexts,
                         sample_interactions=sample_interactions,
                         validation_ratio=validation_ratio)

    def _build_model(self, dim, state=None):
        if state is None:
            # The 0.2.x trainer consumed one linear weight per input and one bias
            # before FM initialization. Keep seeded CPU runs reproducible.
            torch.rand(dim + 1)
            return FMModel(dim=dim, factor_dim=self.factor_dim)

        factors = state.get("factors")
        if factors is None or factors.ndim != 2 or factors.shape[0] != dim:
            raise ValueError(f"FM checkpoint must contain factors of shape ({dim}, factor_dim)")
        return FMModel(dim=dim, factor_dim=factors.shape[1])
