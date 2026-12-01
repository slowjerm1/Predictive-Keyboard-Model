from predictive_keyboard.tokenizer import tokenize


def test_words_and_punctuation():
    assert tokenize("Hello, world!") == ["hello", ",", "world", "!"]


def test_contractions_match_word_tokenize():
    assert tokenize("don't worry, they're here") == ["do", "n't", "worry", ",", "they", "'re", "here"]
    assert tokenize("can't stop, won't stop") == ["ca", "n't", "stop", ",", "wo", "n't", "stop"]
    assert tokenize("I've seen it; he'll know.") == ["i", "'ve", "seen", "it", ";", "he", "'ll", "know", "."]


def test_numbers_and_quotes():
    toks = tokenize('he said "it is 1895" twice')
    assert toks == ["he", "said", '"', "it", "is", "1895", '"', "twice"]


def test_empty():
    assert tokenize("") == []
