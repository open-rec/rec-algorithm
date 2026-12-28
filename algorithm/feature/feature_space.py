"""
The canonical model feature space: which columns feed the model, in which
order, over which
vocabulary.

`UserFeature`/`ItemFeature` fit an encoder on whatever frame they are handed,
so the resulting
column layout is a function of *that frame*. Training fits on the CSVs while
the rank engine fits on
whatever `user:*`/`item:*` keys happen to be in Redis, and the two only agree
by luck: one extra city
shifts every column after it, and the trained weights land on a permuted
feature space with no error
raised. `FeatureSpace` pins the layout down once, and is persisted next to the
checkpoint so serving
reproduces training's encoding exactly rather than re-deriving it.

Fit offline, save alongside the model, load online:

    space = FeatureSpace()
    space.fit(users=users_df, items=items_df)
    space.save("model/lr.features.json")

    space = FeatureSpace.load("model/lr.features.json")   # rank-engine
    user_vectors, item_vectors = space.build_maps(users_df, items_df)
"""

import hashlib
import json
import re

import numpy as np
import pandas as pd
from algorithm.feature.event_feature import event_feature_columns
from algorithm.feature.feature_catalog import (
    FeatureCatalog,
    ModelFeatureSet,
    select_features,
)

# column kinds
ID = "id"  # one-hot over the categories seen at fit time
NUM = "num"  # standardized scalar, missing values imputed to the fitted mean
BOOL = "bool"  # 0/1
MULTI = "multi"  # bag-of-tokens over a separator
HASH = "hash"  # fixed-width signed feature hashing for unbounded text

# user `tags` used to be split on "," and item `tags`/`category` on "/", which
# meant the same
# concept was tokenized two different ways. Accept either so both layouts
# encode identically.
DEFAULT_MULTI_SEP = r"[,/]"

_TRUTHY = {"1", "true", "t", "yes", "y"}

SCHEMA_VERSION = 3
HISTORY_AGE = "event_age_seconds"
NO_HISTORY = "event_no_history"
TIME_INPUTS = {"event_first_time", "event_last_time", "event_count", "event_recency_seconds"}


def history_age(frame):
    """Reconstruct age at each row's snapshot, including Spark point-in-time rows."""
    # last + recency is the snapshot clock. Subtract in seconds before
    # casting to float32. Missing history has a separate indicator, so
    # impute its age at the fitted mean instead of treating it as newborn.
    first = _num_series(frame, "event_first_time")
    last = _num_series(frame, "event_last_time")
    recency = _num_series(frame, "event_recency_seconds")
    count = _num_series(frame, "event_count")
    return (last - first + recency).clip(lower=0).where(count > 0)


def _frame(value, rows=0):
    if value is None:
        return pd.DataFrame(index=range(rows))
    if isinstance(value, pd.DataFrame):
        return value
    return pd.DataFrame(value)


def _str_series(frame, name):
    """
    Missing column -> empty strings, so a frame short one field degrades
    instead of raising.
    """
    if name not in frame.columns:
        return pd.Series([""] * len(frame), index=frame.index, dtype=object)
    return (
        frame[name]
        .map(
            lambda value: (
                ",".join(str(item) for item in value)
                if isinstance(value, (list, tuple, set))
                else value
            )
        )
        .fillna("")
        .astype(str)
    )


def _num_series(frame, name):
    """
    `errors="coerce"` turns junk (and Redis' JSON strings) into NaN rather than
    raising.
    """
    if name not in frame.columns:
        return pd.Series(
            np.full(len(frame), np.nan), index=frame.index, dtype=float
        )
    return pd.to_numeric(frame[name], errors="coerce")


def _bool_series(frame, name):
    if name not in frame.columns:
        return pd.Series(np.zeros(len(frame)), index=frame.index, dtype=float)
    raw = frame[name]
    if raw.dtype == bool:
        return raw.astype(float)
    numeric = pd.to_numeric(raw, errors="coerce")
    # strings such as "true"/"yes" coerce to NaN above; recover them before
    # defaulting to 0
    text = (
        raw.where(numeric.isna())
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    return np.where(
        numeric.notna(), numeric.fillna(0.0) != 0, text.isin(_TRUTHY)
    ).astype(float)


class ColumnSpec(object):
    """One input column plus whatever was learned about it at fit time."""

    def __init__(
        self,
        name="",
        kind=ID,
        sep=DEFAULT_MULTI_SEP,
        feature_id=None,
        hash_dim=0,
    ):
        self.name = name
        self.kind = kind
        self.sep = sep
        self.feature_id = feature_id
        self.hash_dim = int(hash_dim)
        if self.kind == HASH and self.hash_dim < 1:
            raise ValueError("hashed text features require a positive hash_dim")
        # Sorted ID / MULTI vocabulary fixes the column order.
        self.categories = []
        self.mean = 0.0  # NUM
        self.scale = 1.0  # NUM

    @property
    def width(self):
        if self.kind in (NUM, BOOL, HISTORY_AGE, NO_HISTORY):
            return 1
        if self.kind == HASH:
            return self.hash_dim
        return len(self.categories)

    def _tokenize(self, value):
        return [
            t
            for t in (part.strip() for part in re.split(self.sep, value))
            if t
        ]

    @staticmethod
    def _text_tokens(value):
        return re.findall(r"[^\W_]+", value.lower(), flags=re.UNICODE)

    def _numeric_values(self, frame):
        if self.kind == HISTORY_AGE:
            return history_age(frame)
        return _num_series(frame, self.name)

    def fit(self, frame):
        if self.kind == ID:
            self.categories = sorted(set(_str_series(frame, self.name)))
        elif self.kind == MULTI:
            tokens = set()
            for value in _str_series(frame, self.name):
                tokens.update(self._tokenize(value))
            self.categories = sorted(tokens)
        elif self.kind in (NUM, HISTORY_AGE):
            values = self._numeric_values(frame)
            self.mean = float(values.mean()) if values.notna().any() else 0.0
            scale = float(values.std(ddof=0)) if values.notna().any() else 0.0
            # a constant column has zero variance; dividing by it would produce
            # inf/NaN
            self.scale = scale if scale > 1e-12 else 1.0
        return self

    def normalize(self, values):
        return np.clip((values - self.mean) / self.scale, -3.0, 3.0)

    def transform(self, frame):
        rows = len(frame)
        if self.kind == NO_HISTORY:
            count = _num_series(frame, "event_count").fillna(0)
            return (count <= 0).to_numpy(dtype=float).reshape(rows, 1)
        if self.kind in (NUM, HISTORY_AGE):
            values = self._numeric_values(frame).fillna(self.mean)
            # Streaming entities can be far more active than the training
            # population. Bound
            # standardized values to avoid uncontrolled FM quadratic
            # extrapolation while keeping
            # ordinary observations unchanged.
            normalized = self.normalize(values.values)
            return normalized.reshape(rows, 1)
        if self.kind == BOOL:
            return np.asarray(_bool_series(frame, self.name)).reshape(rows, 1)

        if self.kind == HASH:
            out = np.zeros((rows, self.hash_dim), dtype=np.float64)
            for row, value in enumerate(_str_series(frame, self.name)):
                tokens = self._text_tokens(value)
                if not tokens:
                    continue
                scale = 1.0 / np.sqrt(len(tokens))
                for token in tokens:
                    digest = hashlib.blake2b(
                        token.encode("utf-8"), digest_size=8
                    ).digest()
                    number = int.from_bytes(digest, "little")
                    out[row, number % self.hash_dim] += (
                        scale if number & (1 << 63) else -scale
                    )
            return out

        out = np.zeros((rows, len(self.categories)), dtype=np.float64)
        if not self.categories:
            return out
        index = {category: i for i, category in enumerate(self.categories)}
        values = _str_series(frame, self.name)
        if self.kind == ID:
            # unknown categories stay all-zero instead of blowing up, the
            # equivalent of
            # OneHotEncoder(handle_unknown="ignore")
            positions = values.map(index)
            known = positions.notna().values
            out[
                np.arange(rows)[known], positions[known].astype(int).values
            ] = 1.0
        else:
            for row, value in enumerate(values):
                for token in self._tokenize(value):
                    position = index.get(token)
                    if position is not None:
                        out[row, position] += 1.0
        return out

    def to_dict(self):
        payload = {
            "name": self.name,
            "kind": self.kind,
            "sep": self.sep,
            "categories": self.categories,
            "mean": self.mean,
            "scale": self.scale,
            "hash_dim": self.hash_dim,
        }
        if self.feature_id:
            payload["feature"] = self.feature_id
        return payload

    @classmethod
    def from_dict(cls, payload):
        spec = cls(
            name=payload["name"],
            kind=payload["kind"],
            sep=payload.get("sep", DEFAULT_MULTI_SEP),
            feature_id=payload.get("feature"),
            hash_dim=payload.get("hash_dim", 0),
        )
        spec.categories = list(payload.get("categories", []))
        spec.mean = float(payload.get("mean", 0.0))
        spec.scale = float(payload.get("scale", 1.0)) or 1.0
        return spec


def _default_user_columns():
    # `id`/`device_id`/`name`/`phone` are deliberately absent: one-hotting them
    # yields one column
    # per user, which is both useless to a linear model and too wide to build a
    # tensor from.
    columns = [
        ColumnSpec("country", ID),
        ColumnSpec("city", ID),
        ColumnSpec("gender", BOOL),
        ColumnSpec("age", NUM),
        ColumnSpec("tags", MULTI),
    ]
    return columns + [
        ColumnSpec(name, NUM) for name in event_feature_columns("item")
    ]


def _default_item_columns():
    # `title` and `tags` are omitted for the same reason: their vocabulary
    # dwarfs the rest.
    columns = [
        ColumnSpec("category", MULTI),
        ColumnSpec("scene", ID),
        ColumnSpec("weight", NUM),
    ]
    return columns + [
        ColumnSpec(name, NUM) for name in event_feature_columns("user")
    ]


class FeatureSpace(object):
    def __init__(
        self,
        user_columns=None,
        item_columns=None,
        session_columns=None,
        context_columns=None,
        interaction_columns=None,
        catalog_version=None,
        catalog_sha256=None,
        feature_set=None,
        model_type=None,
        target_type="item",
        feature_definitions=None,
    ):
        self.user_columns = (
            user_columns
            if user_columns is not None
            else _default_user_columns()
        )
        self.item_columns = (
            item_columns
            if item_columns is not None
            else _default_item_columns()
        )
        self.session_columns = session_columns or []
        self.context_columns = context_columns or []
        self.interaction_columns = interaction_columns or []
        self.catalog_version = catalog_version
        self.catalog_sha256 = catalog_sha256
        self.feature_set = feature_set
        self.model_type = model_type
        self.target_type = target_type
        self.feature_definitions = feature_definitions
        self.fitted = False

    @classmethod
    def for_model(cls, model_type, target_type="item", selection=None, *,
                  relative_time=False):
        """
        Build an unfitted space from the model's catalog-backed feature-set
        declaration.
        """
        selected = ModelFeatureSet.for_model(model_type)
        chosen = select_features(model_type, target_type, selection)
        catalog = FeatureCatalog.load()

        def columns(items, entity=False):
            # Keep the source IDs and fingerprints. Recency already represents
            # time since the last event, freeing its raw epoch slot for a flag.
            # Never introduce unselected dependencies into a custom subset.
            kinds = {}
            names = {d["column"] for _, d in items}
            if entity and relative_time and names & {"event_first_time", "event_last_time"}:
                if not TIME_INPUTS <= names:
                    raise ValueError("relative event time requires " + ", ".join(sorted(TIME_INPUTS)))
                kinds = {"event_first_time": HISTORY_AGE, "event_last_time": NO_HISTORY}
            return [
                ColumnSpec(
                    name=definition["column"],
                    kind=kinds.get(definition["column"], definition["kind"]),
                    sep=definition.get("sep", DEFAULT_MULTI_SEP),
                    feature_id=feature_id,
                    hash_dim=definition.get("hash_dim", 0),
                )
                for feature_id, definition in items
            ]

        if target_type not in ("item", "user"):
            raise ValueError("target_type must be item or user")
        source = [(key, catalog.require(key)) for key in chosen["user"]]
        target = [(key, catalog.require(key)) for key in chosen["candidate"]]
        sessions = [(key, catalog.require(key))
                    for key in chosen.get("session", [])]
        contexts = [(key, catalog.require(key))
                    for key in chosen.get("context", [])]
        interactions = [(key, catalog.require(key))
                        for key in chosen.get("interaction", [])]
        fingerprint = {
            key: catalog.fingerprint(key)
            for key in set(sum(chosen.values(), []))
        }
        return cls(
            user_columns=columns(source, entity=True),
            item_columns=columns(target, entity=True),
            session_columns=columns(sessions),
            context_columns=columns(contexts),
            interaction_columns=columns(interactions),
            catalog_version=selected.catalog_version,
            catalog_sha256=selected.catalog_sha256,
            feature_set=selected.name,
            model_type=selected.model_type,
            target_type=target_type,
            feature_definitions=fingerprint,
        )

    @property
    def selection(self):
        roles = {
            "user": [column.feature_id for column in self.user_columns],
            "candidate": [column.feature_id for column in self.item_columns],
            "session": [column.feature_id for column in self.session_columns],
            "context": [column.feature_id for column in self.context_columns],
            "interaction": [column.feature_id for column in self.interaction_columns],
        }
        return {role: values for role, values in roles.items()
                if values or role in ("user", "candidate")}

    @property
    def user_width(self):
        return sum(column.width for column in self.user_columns)

    @property
    def item_width(self):
        return sum(column.width for column in self.item_columns)

    @property
    def session_width(self):
        return sum(column.width for column in self.session_columns)

    @property
    def context_width(self):
        return sum(column.width for column in self.context_columns)

    @property
    def interaction_width(self):
        return sum(column.width for column in self.interaction_columns)

    @property
    def dim(self):
        """
        The model's in_features — user vector and item vector concatenated.
        """
        return (self.user_width + self.item_width + self.session_width
                + self.context_width + self.interaction_width)

    def fit(self, users=None, items=None, sessions=None, contexts=None,
            interactions=None):
        for column in self.user_columns:
            column.fit(users)
        for column in self.item_columns:
            column.fit(items)
        for column in self.session_columns:
            column.fit(_frame(sessions))
        for column in self.context_columns:
            column.fit(_frame(contexts))
        for column in self.interaction_columns:
            column.fit(_frame(interactions))
        self.fitted = True
        return self

    def _require_fitted(self):
        if not self.fitted:
            raise RuntimeError(
                "FeatureSpace is not fitted yet; call fit() or load() first"
            )

    def transform_users(self, users):
        self._require_fitted()
        return np.hstack(
            [column.transform(users) for column in self.user_columns]
        )

    def transform_items(self, items):
        self._require_fitted()
        return np.hstack(
            [column.transform(items) for column in self.item_columns]
        )

    @staticmethod
    def _transform(columns, frame):
        frame = _frame(frame)
        if not columns:
            return np.zeros((len(frame), 0), dtype=np.float64)
        return np.hstack([column.transform(frame) for column in columns])

    def transform_sessions(self, sessions):
        self._require_fitted()
        return self._transform(self.session_columns, sessions)

    def transform_contexts(self, contexts):
        self._require_fitted()
        return self._transform(self.context_columns, contexts)

    def transform_dense_context(self, values):
        """Encode prevalidated numeric and binary arrays without constructing a DataFrame."""
        self._require_fitted()
        parts = []
        for column in self.context_columns:
            array = values[column.name]
            if column.kind == NUM:
                parts.append(column.normalize(array))
            elif column.kind == BOOL:
                parts.append(array != 0)
            else:
                raise ValueError("dense context requires numeric or binary columns")
        return np.column_stack(parts)

    def transform_interactions(self, interactions):
        self._require_fitted()
        return self._transform(self.interaction_columns, interactions)

    def transform_candidates(self, users, items, sessions=None, contexts=None,
                             interactions=None):
        """Encode aligned ranking rows in canonical role order."""
        frames = [self.transform_users(users), self.transform_items(items)]
        rows = len(users)
        for value, transform in ((sessions, self.transform_sessions),
                                 (contexts, self.transform_contexts),
                                 (interactions, self.transform_interactions)):
            value = _frame(value, rows)
            if len(value) != rows:
                raise ValueError("all ranking feature frames must be row-aligned")
            frames.append(transform(value))
        return np.hstack(frames)

    def build_maps(self, users=None, items=None):
        """
        id -> encoded row, for both frames. The one place training and serving
        share.
        """
        return (
            self._build_map(users, self.transform_users(users)),
            self._build_map(items, self.transform_items(items)),
        )

    @staticmethod
    def _build_map(frame, encoded):
        if "id" not in frame.columns:
            raise KeyError(
                "frame must carry an 'id' column to key the feature map by"
            )
        # a duplicated id keeps the last row, matching the previous
        # dict-comprehension behaviour
        return {raw_id: encoded[i] for i, raw_id in enumerate(frame["id"])}

    def to_dict(self):
        payload = {
            "version": SCHEMA_VERSION,
            "user": [column.to_dict() for column in self.user_columns],
            "item": [column.to_dict() for column in self.item_columns],
            "session": [column.to_dict() for column in self.session_columns],
            "context": [column.to_dict() for column in self.context_columns],
            "interaction": [column.to_dict() for column in self.interaction_columns],
            "user_width": self.user_width,
            "item_width": self.item_width,
            "session_width": self.session_width,
            "context_width": self.context_width,
            "interaction_width": self.interaction_width,
            "input_dim": self.dim,
            "target_type": self.target_type,
        }
        if self.catalog_version is not None:
            payload["catalog_version"] = self.catalog_version
        if self.catalog_sha256:
            payload["catalog_sha256"] = self.catalog_sha256
        if self.feature_set:
            payload["feature_set"] = self.feature_set
        if self.model_type:
            payload["model_type"] = self.model_type
        if self.feature_definitions is not None:
            payload["feature_definitions"] = self.feature_definitions
            payload["feature_selection"] = self.selection
        return payload

    @classmethod
    def from_dict(cls, payload):
        version = payload.get("version")
        if version not in (1, 2, SCHEMA_VERSION):
            raise ValueError(
                f"unsupported feature space version {version}, "
                f"expected {SCHEMA_VERSION}"
            )
        for role in ("user", "item", "session", "context", "interaction"):
            columns = payload.get(role, [])
            derived = [(c["name"], c["kind"]) for c in columns
                       if c["kind"] in (HISTORY_AGE, NO_HISTORY)]
            if derived and (
                version != SCHEMA_VERSION or role not in ("user", "item")
                or not TIME_INPUTS <= {c["name"] for c in columns}
                or sorted(derived) != [("event_first_time", HISTORY_AGE),
                                       ("event_last_time", NO_HISTORY)]
            ):
                raise ValueError("invalid relative event time encoders")
        catalog_sha256 = payload.get("catalog_sha256")
        definitions = payload.get("feature_definitions")
        if definitions is not None:
            installed = FeatureCatalog.load()
            referenced = {
                column.get("feature")
                for role in ("user", "item", "session", "context", "interaction")
                for column in payload.get(role, [])
            }
            if not definitions or referenced != set(definitions):
                raise ValueError(
                    "feature definition references do not match encoders"
                )
            for feature_id, fingerprint in definitions.items():
                if installed.fingerprint(feature_id) != fingerprint:
                    raise ValueError(
                        "incompatible feature definition: %s" % feature_id
                    )
        elif catalog_sha256:
            installed = FeatureCatalog.load()
            if (
                payload.get("catalog_version") != installed.version
                or catalog_sha256 != installed.sha256
            ):
                raise ValueError(
                    "feature space was built from a different feature catalog"
                )
        space = cls(
            user_columns=[
                ColumnSpec.from_dict(item) for item in payload["user"]
            ],
            item_columns=[
                ColumnSpec.from_dict(item) for item in payload["item"]
            ],
            session_columns=[ColumnSpec.from_dict(item)
                             for item in payload.get("session", [])],
            context_columns=[ColumnSpec.from_dict(item)
                             for item in payload.get("context", [])],
            interaction_columns=[ColumnSpec.from_dict(item)
                                 for item in payload.get("interaction", [])],
            catalog_version=payload.get("catalog_version"),
            catalog_sha256=catalog_sha256,
            feature_set=payload.get("feature_set"),
            model_type=payload.get("model_type"),
            target_type=payload.get("target_type", "item"),
            feature_definitions=definitions,
        )
        expected_selection = payload.get("feature_selection")
        actual_selection = space.selection
        if version == 1 and expected_selection is not None:
            actual_selection = {key: actual_selection[key]
                                for key in ("user", "candidate")}
        if expected_selection is not None and expected_selection != actual_selection:
            raise ValueError(
                "feature selection does not match fitted encoders"
            )
        space.fitted = True
        for key, actual in (
            ("user_width", space.user_width),
            ("item_width", space.item_width),
            ("session_width", space.session_width),
            ("context_width", space.context_width),
            ("interaction_width", space.interaction_width),
            ("input_dim", space.dim),
        ):
            expected = payload.get(key)
            if expected is not None and int(expected) != actual:
                raise ValueError(
                    "feature space %s=%s, computed %s"
                    % (key, expected, actual)
                )
        return space

    def save(self, path):
        self._require_fitted()
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, sort_keys=True)
        return str(path)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))
