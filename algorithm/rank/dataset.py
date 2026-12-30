"""Shared event labels, temporal splits and feature encoding for rank training."""

import numpy as np
import torch
from pandas import DataFrame
from torch.utils.data import Dataset

from algorithm.feature.feature_space import FeatureSpace
from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.user_feature import UserFeature

CLICK = "click"
EXPOSE = "expose"
LABELLED_EVENTS = (CLICK, EXPOSE)


class EventDataSet(Dataset):
    """Encode labelled events in the same column order as the serving feature space."""

    def __init__(
        self,
        user_feature: UserFeature = None,
        item_feature: ItemFeature = None,
        events: DataFrame = None,
        feature_space: FeatureSpace = None,
        sample_users: DataFrame = None,
        sample_items: DataFrame = None,
        sample_sessions: DataFrame = None,
        sample_contexts: DataFrame = None,
        sample_interactions: DataFrame = None,
        validation_ratio: float = 0.2,
        target_type: str = "item",
    ):
        self.user_feature = user_feature
        self.item_feature = item_feature
        self.raw_events = events
        self.events = None
        self.space = None
        self.user_feature_map = None
        self.item_feature_map = None
        self.labels = None
        self.dim = 1
        self.sample_users = sample_users
        self.sample_items = sample_items
        self.sample_sessions = sample_sessions
        self.sample_contexts = sample_contexts
        self.sample_interactions = sample_interactions
        self.validation_ratio = validation_ratio
        self.target_type = target_type
        self.preprocess(feature_space)

    @property
    def feature_dim(self):
        return self.dim

    @property
    def feature_space(self):
        return self.space

    def preprocess(self, feature_space=None):
        space = feature_space if feature_space is not None else FeatureSpace()
        candidate_frame = (
            self.item_feature.items
            if hasattr(self.item_feature, "items")
            else self.item_feature.users
        )
        # Match clicks to the exact impression. Without a trace, repeated
        # exposures remain independent observations.
        events = self.raw_events
        labelled = events[events["type"].isin(LABELLED_EVENTS)].copy()
        labelled["_sample_position"] = np.arange(len(labelled))
        raw_label_count = len(labelled)
        has_trace_id = (
            "trace_id" in labelled.columns
            and labelled["trace_id"].fillna("").astype(str).ne("").any()
        )
        if has_trace_id:
            identity = ["trace_id", "user_id", "item_id"]
            if "scene" in labelled.columns:
                identity.append("scene")
            valid_trace = labelled["trace_id"].fillna("").astype(str).ne("")
            clicked = labelled[(labelled["type"] == CLICK) & valid_trace][
                identity
            ]
            clicked = clicked.drop_duplicates()
            clicked["_clicked_impression"] = True
            labelled = labelled.merge(clicked, how="left", on=identity)
            labelled = labelled[
                ~(
                    (labelled["type"] == EXPOSE)
                    & labelled["_clicked_impression"].eq(True)
                )
            ]
            labelled = labelled.drop(columns=["_clicked_impression"])
        events = labelled
        keep = events["user_id"].isin(
            set(self.user_feature.users["id"])
        ) & events["item_id"].isin(set(candidate_frame["id"]))
        self.events = events[keep].copy()
        if "time" in self.events.columns:
            # Keep the original order for equal event timestamps.
            self.events = self.events.sort_values("time", kind="mergesort")
        self.events = self.events.reset_index(drop=True)
        self.labels = (self.events["type"] == CLICK).astype(np.float32)

        train_indices, _ = self.split_indices(self.validation_ratio)
        if not space.fitted:
            if self.sample_users is not None and self.sample_items is not None:
                positions = self.events.iloc[train_indices][
                    "_sample_position"
                ].to_numpy()
                fit_users = self.sample_users.iloc[positions]
                fit_items = self.sample_items.iloc[positions]
            else:
                train_events = self.events.iloc[train_indices]
                fit_users = self.user_feature.users[
                    self.user_feature.users["id"].isin(train_events["user_id"])
                ]
                fit_items = candidate_frame[
                    candidate_frame["id"].isin(train_events["item_id"])
                ]
            positions = self.events.iloc[train_indices]["_sample_position"].to_numpy()
            dynamic = []
            for frame in (self.sample_sessions, self.sample_contexts,
                          self.sample_interactions):
                dynamic.append(frame.iloc[positions] if frame is not None else None)
            space.fit(users=fit_users, items=fit_items, sessions=dynamic[0],
                      contexts=dynamic[1], interactions=dynamic[2])
        self._bind(space)

        # plain numpy for __getitem__: a DataFrame.iloc lookup per sample
        # dominated data loading
        self._user_ids = self.events["user_id"].to_numpy()
        self._item_ids = self.events["item_id"].to_numpy()
        self._label_values = self.labels.to_numpy()
        self._sample_user_values = None
        self._sample_item_values = None
        self._sample_dynamic_values = None
        if self.sample_users is not None or self.sample_items is not None:
            if self.sample_users is None or self.sample_items is None:
                raise ValueError(
                    "point-in-time training requires both aligned "
                    "sample frames"
                )
            positions = self.events["_sample_position"].to_numpy()
            if (
                len(self.sample_users) != raw_label_count
                or len(self.sample_items) != raw_label_count
            ):
                raise ValueError(
                    "point-in-time feature rows must align with "
                    "labelled events"
                )
            aligned_users = self.sample_users.iloc[positions].reset_index(
                drop=True
            )
            aligned_items = self.sample_items.iloc[positions].reset_index(
                drop=True
            )
            self._sample_user_values = space.transform_users(
                aligned_users
            ).astype(np.float32)
            self._sample_item_values = space.transform_items(
                aligned_items
            ).astype(np.float32)
            rows = len(aligned_items)
            dynamic_frames = []
            for frame in (self.sample_sessions, self.sample_contexts,
                          self.sample_interactions):
                dynamic_frames.append(
                    frame.iloc[positions].reset_index(drop=True)
                    if frame is not None else DataFrame(index=range(rows)))
            self._sample_dynamic_values = np.hstack((
                space.transform_sessions(dynamic_frames[0]),
                space.transform_contexts(dynamic_frames[1]),
                space.transform_interactions(dynamic_frames[2]),
            )).astype(np.float32)

    def split_indices(self, val_ratio=None):
        """
        Return deterministic train/validation indices used before encoder
        fitting and training.
        """
        ratio = self.validation_ratio if val_ratio is None else val_ratio
        total = len(self.events)
        val_size = int(total * ratio) if ratio else 0
        if val_size <= 0 or val_size >= total:
            return np.arange(total), np.array([], dtype=int)
        if self.target_type == "user":
            train_indices, validation_indices = [], []
            labels = self.labels.to_numpy()
            for label in np.unique(labels):
                indices = np.flatnonzero(labels == label)
                label_val_size = max(1, int(len(indices) * ratio))
                if label_val_size >= len(indices):
                    train_indices.extend(indices.tolist())
                else:
                    train_indices.extend(indices[:-label_val_size].tolist())
                    validation_indices.extend(
                        indices[-label_val_size:].tolist()
                    )
            if validation_indices:
                return np.array(sorted(train_indices)), np.array(
                    sorted(validation_indices)
                )
        boundary = total - val_size
        return np.arange(boundary), np.arange(boundary, total)

    def _bind(self, space):
        candidate_frame = (
            self.item_feature.items
            if hasattr(self.item_feature, "items")
            else self.item_feature.users
        )
        self.space = space
        user_map, item_map = space.build_maps(
            users=self.user_feature.users, items=candidate_frame
        )
        self.user_feature_map = {
            k: v.astype(np.float32) for k, v in user_map.items()
        }
        self.item_feature_map = {
            k: np.concatenate((v, np.zeros(
                space.session_width + space.context_width + space.interaction_width
            ))).astype(np.float32) for k, v in item_map.items()
        }
        self.dim = space.dim

    def rebind_space(self, space):
        """
        Re-encode against an already fitted space, e.g. the one saved with a
        checkpoint.
        """
        self.preprocess(space)

    def __len__(self):
        return len(self.events)

    def __getitem__(self, idx):
        if self._sample_user_values is None:
            user = self.user_feature_map[self._user_ids[idx]]
            item = self.item_feature_map[self._item_ids[idx]]
        else:
            user = self._sample_user_values[idx]
            item = np.concatenate((self._sample_item_values[idx], self._sample_dynamic_values[idx]))
        label = torch.tensor(self._label_values[idx], dtype=torch.float32)
        return torch.from_numpy(user), torch.from_numpy(item), label

    def matrix(self, indices):
        """Return a float32 feature matrix and labels in the requested sample order."""
        indices = np.asarray(indices, dtype=int)
        features = np.empty((len(indices), self.feature_dim), dtype=np.float32)
        if self._sample_user_values is None:
            width = self.user_feature_width
            for row, idx in enumerate(indices):
                features[row, :width] = self.user_feature_map[self._user_ids[idx]]
                features[row, width:] = self.item_feature_map[self._item_ids[idx]]
        else:
            # Copy one feature block at a time to avoid a second full training matrix.
            start = 0
            for block in (self._sample_user_values, self._sample_item_values,
                          self._sample_dynamic_values):
                end = start + block.shape[1]
                features[:, start:end] = block[indices]
                start = end
        return features, self._label_values[indices]

    @property
    def positive_rate(self):
        """
        Share of clicks among the labelled events. 0.0 or 1.0 means there is
        nothing to learn.
        """
        if not len(self._label_values):
            return 0.0
        return float(self._label_values.mean())

    @property
    def user_feature_width(self):
        """
        Width of one user vector, needed to stand in for a user we have no
        features for.
        """
        return self.space.user_width if self.space else 0

    def user_feature_by_id(self, user_id):
        """
        None when unknown — scoring an id absent from the training data is
        expected, not fatal.
        """
        return self.user_feature_map.get(user_id)

    def item_feature_by_id(self, item_id):
        return self.item_feature_map.get(item_id)
