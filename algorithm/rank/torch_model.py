"""Training, evaluation and checkpoint handling shared by PyTorch rankers."""

from abc import abstractmethod
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from algorithm.feature.feature_space import FeatureSpace
from algorithm.rank.dataset import CLICK, EXPOSE, EventDataSet
from algorithm.rank.model import RecModel
from algorithm.utils.file_util import DEFAULT_SCENE, feature_path, rank_model_path

TRAINING_SEED = 42


def seeded_model(model_class, *args, **kwargs):
    """Initialize a CPU training model independently of other jobs in this process."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(TRAINING_SEED)
        return model_class(*args, **kwargs)


class TorchRecModel(RecModel):
    family: str

    @abstractmethod
    def _build_model(self, dim, state=None):
        """Construct the network for a fresh run or a validated checkpoint."""

    def __init__(
        self,
        user_feature=None,
        item_feature=None,
        events=None,
        feature_space=None,
        scene=DEFAULT_SCENE,
        model_file=None,
        feature_file=None,
        model_type=None,
        target_type="item",
        sample_users=None,
        sample_items=None,
        sample_sessions=None,
        sample_contexts=None,
        sample_interactions=None,
        validation_ratio=0.2,
    ):
        super().__init__()
        self.scene = scene
        self.model_file = str(model_file or rank_model_path(scene) / f"{self.family}.pth")
        self.feature_file = str(feature_file or feature_path(scene) / f"{self.family}.features.json")
        self.target_type = target_type

        if feature_space is None and Path(self.feature_file).exists():
            feature_space = FeatureSpace.load(self.feature_file)
        if feature_space is None:
            feature_space = FeatureSpace.for_model(model_type or self.family, target_type)

        self.dataset = EventDataSet(
            user_feature=user_feature,
            item_feature=item_feature,
            events=events,
            feature_space=feature_space,
            sample_users=sample_users,
            sample_items=sample_items,
            sample_sessions=sample_sessions,
            sample_contexts=sample_contexts,
            sample_interactions=sample_interactions,
            validation_ratio=validation_ratio,
            target_type=target_type,
        )
        self.model = self._build_model(self.dataset.feature_dim)

    def exists(self):
        """
        True when both artifacts are already on disk, so training can be
        skipped.
        """
        return (
            Path(self.model_file).exists() and Path(self.feature_file).exists()
        )

    def load_or_train(self, force=False, **train_kwargs):
        """
        Load the persisted model when there is one, otherwise train and persist
        it.

        Returns True if it trained. `force=True` retrains and overwrites
        regardless.
        """
        if not force and self.exists():
            self.load()
            print(
                f"loaded {self.model_file} (dim "
                f"{self.model.dim}); skipping training"
            )
            return False
        self.train(**train_kwargs)
        self.save()
        return True

    def score(self, user_id="", item_ids=None):
        """Score in input order. Unknown users use zeros and unknown items score zero."""
        if not item_ids:
            return []

        self.model.eval()
        user_features = self.dataset.user_feature_by_id(user_id)
        if user_features is None:
            user_features = np.zeros(
                self.dataset.user_feature_width, dtype=np.float32
            )
        user_tensor = torch.tensor(user_features, dtype=torch.float32)

        scores = {}
        batch_features, scored_ids = [], []
        for item_id in item_ids:
            item_features = self.dataset.item_feature_by_id(item_id)
            if item_features is None:
                scores[item_id] = 0.0
                continue
            batch_features.append(
                torch.cat(
                    (
                        user_tensor,
                        torch.tensor(item_features, dtype=torch.float32),
                    ),
                    dim=0,
                )
            )
            scored_ids.append(item_id)

        if batch_features:
            with torch.no_grad():
                # Keep singleton batches one-dimensional.
                predictions = (
                    self.model(torch.stack(batch_features))
                    .reshape(-1)
                    .tolist()
                )
            scores.update(zip(scored_ids, predictions))

        return [scores[item_id] for item_id in item_ids]

    def train(
        self,
        epoch_num=10,
        batch_size=100,
        shuffle=True,
        learning_rate=0.01,
        val_ratio=0.2,
        seed=TRAINING_SEED,
    ):
        """Train on the earlier samples and restore the best validation AUC."""
        if not len(self.dataset):
            print(
                "no labelled events to train on — is the "
                "event data empty, or do its "
                "user_id/item_id values not appear in the user/item frames?"
            )
            return

        positive_rate = self.dataset.positive_rate
        if positive_rate in (0.0, 1.0):
            print(
                f"warning: every labelled event carries the "
                f"same label (click rate "
                f"{positive_rate:.0%}) — loss will collapse "
                f"against a constant predictor and AUC "
                f"is undefined. Check that the event data "
                f"holds both '{CLICK}' and '{EXPOSE}'."
            )

        train_set, val_set = self._split(val_ratio=val_ratio, seed=seed)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        dataloader = DataLoader(
            dataset=train_set, batch_size=batch_size, shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed),
        )
        best_auc, best_state = None, None

        for epoch in range(epoch_num):
            self.model.train()
            epoch_loss, batches = 0.0, 0
            for user, item, label in dataloader:
                x = torch.cat((user, item), dim=1)
                y_pred = self.model(x)
                loss = criterion(y_pred.reshape(-1), label)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                batches += 1

            if not batches:
                print(
                    f"epoch {epoch + 1}/{epoch_num}, no batches — "
                    f"is the event data empty?"
                )
                continue
            message = (
                f"epoch {epoch + 1}/{epoch_num}, "
                f"loss:{epoch_loss / batches:.4f}"
            )
            auc = self.evaluate(val_set, batch_size=batch_size)
            if auc is not None:
                message += f", val auc:{auc:.4f}"
                if best_auc is None or auc > best_auc:
                    best_auc = auc
                    best_state = {
                        name: value.detach().clone()
                        for name, value in self.model.state_dict().items()
                    }
            print(message)
        if best_state is not None:
            self.model.load_state_dict(best_state)
            print(f"restored best validation checkpoint (auc:{best_auc:.4f})")

    def _split(self, val_ratio=0.2, seed=42):
        training, validation = self.dataset.split_indices(val_ratio)
        if not len(validation):
            return self.dataset, None
        return Subset(self.dataset, training.tolist()), Subset(
            self.dataset, validation.tolist()
        )

    def evaluate(self, dataset=None, batch_size=100):
        """
        AUC over `dataset`, or None when it is empty or single-class (AUC is
        undefined then).
        """
        if dataset is None or not len(dataset):
            return None
        self.model.eval()
        predictions, labels = [], []
        with torch.no_grad():
            for user, item, label in DataLoader(
                dataset=dataset, batch_size=batch_size
            ):
                predictions.extend(
                    self.model(torch.cat((user, item), dim=1))
                    .reshape(-1)
                    .tolist()
                )
                labels.extend(label.tolist())
        if len(set(labels)) < 2:
            return None
        from sklearn.metrics import roc_auc_score

        return roc_auc_score(labels, predictions)

    def save(self):
        torch.save(self.model.state_dict(), self.model_file)
        # The rank engine loads a bare state dict and a separate feature vocabulary.
        self.dataset.feature_space.save(self.feature_file)
        print(
            f"saved {self.model_file} and "
            f"{self.feature_file} (dim {self.model.dim})"
        )

    def load(self):
        if Path(self.feature_file).exists():
            self.dataset.rebind_space(FeatureSpace.load(self.feature_file))
        state = torch.load(self.model_file, map_location="cpu", weights_only=True)
        dim = self.dataset.feature_dim
        weight = state.get("linear.weight")
        if weight is None or weight.ndim != 2:
            raise ValueError(f"{self.model_file} has no two-dimensional linear.weight")
        if weight.shape[1] != dim:
            raise ValueError(
                f"{self.model_file} was trained with dim={weight.shape[1]}, "
                f"but the current feature space yields dim={dim}. "
                f"Use its {self.family}.features.json sidecar."
            )
        model = self._build_model(dim, state)
        model.load_state_dict(state)
        model.eval()
        self.model = model
