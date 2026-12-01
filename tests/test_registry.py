import pytest

from predictive_keyboard.model import PredictiveKeyboard
from predictive_keyboard.registry import ModelRegistry


def test_version_lifecycle(tmp_path):
    reg = ModelRegistry(tmp_path / "registry")
    model = PredictiveKeyboard(vocab_size=10, embed_dim=4, hidden_dim=8)

    v1 = reg.save_version(model, meta={"metrics": {"val_loss": 3.0}})
    assert reg.get_active_version() == v1  # first version auto-activates

    v2 = reg.save_version(model, meta={"metrics": {"val_loss": 2.0}})
    assert reg.get_active_version() == v1
    assert v2 == "v2"

    reg.set_candidate(v2)
    assert reg.get_candidate_version() == v2
    reg.activate(v2)
    assert reg.get_active_version() == v2
    assert reg.get_candidate_version() is None  # promoted candidate clears slot

    status = reg.status()
    assert status[v2]["role"] == "active"
    assert status[v1]["role"] == "archived"


def test_load_model_roundtrip(tmp_path):
    reg = ModelRegistry(tmp_path / "registry")
    model = PredictiveKeyboard(vocab_size=10, embed_dim=4, hidden_dim=8)
    name = reg.save_version(model, meta={})
    loaded = reg.load_model(name)
    assert loaded.vocab_size == 10


def test_unknown_version(tmp_path):
    reg = ModelRegistry(tmp_path / "registry")
    with pytest.raises(KeyError):
        reg.activate("v99")
    with pytest.raises(FileNotFoundError):
        reg.load_model("v99")
