"""Resolve the distribution model directory independently of generated artifacts."""
from algorithm.utils import file_util


def test_model_home_prefers_explicit_paths_and_the_distribution(tmp_path, monkeypatch):
    checkout = tmp_path / "rec-algorithm"
    monkeypatch.setattr(file_util, "root_path", lambda: checkout)
    monkeypatch.delenv("OPENREC_MODEL_HOME", raising=False)
    monkeypatch.delenv("OPENREC_MODEL_ROOT", raising=False)
    (tmp_path / "model/rank").mkdir(parents=True)
    assert file_util.model_home() == checkout / "model"
    shared = tmp_path / "openrec/model"
    catalog = shared / "feature/catalog/feature.catalog.json"
    catalog.parent.mkdir(parents=True)
    catalog.touch()
    assert file_util.model_home() == shared
    monkeypatch.setenv("OPENREC_MODEL_ROOT", str(tmp_path / "custom"))
    assert file_util.model_home() == tmp_path / "custom"
    monkeypatch.setenv("OPENREC_MODEL_HOME", str(tmp_path / "explicit"))
    assert file_util.model_home() == tmp_path / "explicit"
