import pandas as pd

from src.data import deduplicate, match_size, split


def make_df(n=1000, spam_share=0.15):
    n_spam = int(n * spam_share)
    return pd.DataFrame({"text": [f"message number {i}" for i in range(n)],
                         "label": [1] * n_spam + [0] * (n - n_spam)})


def test_deduplicate_removes_normalised_copies():
    df = pd.DataFrame({"text": ["Win  a prize", "win a prize", "hello"], "label": [1, 1, 0]})
    clean, removed = deduplicate(df)
    assert removed == 1 and len(clean) == 2


def test_split_is_80_10_10_and_stratified():
    df = make_df()
    train, val, test = split(df, seed=42)
    assert (len(train), len(val), len(test)) == (800, 100, 100)
    for part in (train, val, test):
        assert abs(part.label.mean() - 0.15) < 0.01


def test_split_has_no_overlap():
    train, val, test = split(make_df(), seed=43)
    assert not (set(train.text) & set(test.text)) and not (set(val.text) & set(test.text))


def test_split_is_reproducible():
    a = split(make_df(), seed=44)[2]
    b = split(make_df(), seed=44)[2]
    assert a.equals(b)


def test_match_size_keeps_class_share():
    out = match_size(make_df(2000, 0.3), 1000, seed=42)
    assert len(out) == 1000 and abs(out.label.mean() - 0.3) < 0.01
