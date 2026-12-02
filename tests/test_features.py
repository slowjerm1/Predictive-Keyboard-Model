from predictive_keyboard.features import FeatureStore, dataset_summary


def test_frequency_ranked_vocab(tiny_tokens):
    store = FeatureStore.build(tiny_tokens)
    # most frequent word gets index 0
    assert store.decode(0) == max(store.train_distribution, key=store.train_distribution.get)
    assert store.vocab_size == len(store.word2idx)


def test_encode_decode_roundtrip(tiny_tokens):
    store = FeatureStore.build(tiny_tokens)
    words = ["holmes", "looked", "at"]
    ids = store.encode(words)
    assert [store.decode(i) for i in ids] == words


def test_context_features_pads_short_input(tiny_tokens):
    store = FeatureStore.build(tiny_tokens)
    ids = store.context_features("holmes")
    assert len(ids) == store.context_length
    assert ids[-1] == store.word2idx["holmes"]


def test_context_features_drops_oov(tiny_tokens):
    store = FeatureStore.build(tiny_tokens)
    ids = store.context_features("xyzzy holmes looked at frobnicate")
    words = [store.decode(i) for i in ids]
    assert words == ["holmes", "looked", "at"]


def test_save_load_roundtrip(tmp_path, tiny_tokens):
    store = FeatureStore.build(tiny_tokens, data_hash="abc123")
    store.save(tmp_path / "fs")
    loaded = FeatureStore.load(tmp_path / "fs")
    assert loaded.word2idx == store.word2idx
    assert loaded.data_hash == "abc123"
    assert loaded.train_distribution == store.train_distribution


def test_summary(tiny_tokens):
    store = FeatureStore.build(tiny_tokens)
    summary = dataset_summary(store)
    assert summary["vocab_size"] == store.vocab_size
    assert len(summary["top_words"]) == 10
