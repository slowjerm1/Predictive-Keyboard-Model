import torch

from predictive_keyboard.dataset import build_sequences, encode_dataset, make_loaders, train_val_split


def test_sliding_window(tiny_tokens):
    contexts, targets = build_sequences(tiny_tokens)
    assert len(contexts) == len(targets) == len(tiny_tokens) - 3
    assert contexts[0] == tiny_tokens[:3]
    assert targets[0] == tiny_tokens[3]


def test_encode_shapes(tiny_tokens):
    from predictive_keyboard.features import FeatureStore

    store = FeatureStore.build(tiny_tokens)
    X, y = encode_dataset(tiny_tokens, store.word2idx)
    assert X.shape == (len(tiny_tokens) - 3, 3)
    assert y.shape == (len(tiny_tokens) - 3,)
    assert X.dtype == torch.long


def test_split_and_loaders(tiny_tokens):
    from predictive_keyboard.features import FeatureStore

    store = FeatureStore.build(tiny_tokens)
    X, y = encode_dataset(tiny_tokens, store.word2idx)
    (X_tr, y_tr), (X_val, y_val) = train_val_split(X, y, val_fraction=0.1)
    assert X_tr.shape[0] + X_val.shape[0] == X.shape[0]
    train_loader, val_loader = make_loaders(X_tr, y_tr, X_val, y_val, batch_size=16)
    xb, yb = next(iter(train_loader))
    assert xb.shape[1] == 3 and yb.shape[0] == xb.shape[0]
