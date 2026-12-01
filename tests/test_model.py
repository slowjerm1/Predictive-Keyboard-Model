import torch

from predictive_keyboard.model import PredictiveKeyboard, load_checkpoint, save_checkpoint


def test_forward_shape():
    model = PredictiveKeyboard(vocab_size=50, embed_dim=8, hidden_dim=16)
    out = model(torch.randint(0, 50, (4, 3)))
    assert out.shape == (4, 50)


def test_predict_topk():
    model = PredictiveKeyboard(vocab_size=50, embed_dim=8, hidden_dim=16)
    idx, probs = model.predict_topk(torch.randint(0, 50, (2, 3)), k=3)
    assert idx.shape == (2, 3) and probs.shape == (2, 3)
    assert torch.all(probs >= 0) and torch.all(probs <= 1)
    # probs sorted descending
    assert torch.all(probs[:, 0] >= probs[:, 1])


def test_checkpoint_roundtrip(tmp_path):
    model = PredictiveKeyboard(vocab_size=30, embed_dim=4, hidden_dim=8)
    save_checkpoint(model, tmp_path / "m.pt")
    loaded = load_checkpoint(tmp_path / "m.pt")
    x = torch.randint(0, 30, (1, 3))
    assert torch.allclose(model(x), loaded(x))
    assert loaded.config() == model.config()
