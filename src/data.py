"""Data loading, deduplication and seeded stratified 80/10/10 splits (MVP-1, issue #5)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SMS_FILE = RAW / "SMSSpamCollection"      # UCI SMS Spam Collection (tab-separated)
EMAIL_FILE = RAW / "enron_spam.csv"       # Enron-Spam CSV with a text and a label column


def _normalise(text: str) -> str:
    """Lower-case and collapse whitespace so near-identical copies count as duplicates."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def load_sms(path: Path = SMS_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"], quoting=3, encoding="latin-1")
    df["label"] = (df["label"].str.strip().str.lower() == "spam").astype(int)
    return df[["text", "label"]]


def load_email(path: Path = EMAIL_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    cols = {c.lower(): c for c in df.columns}
    text_col = next(cols[c] for c in ("text", "message", "body", "email") if c in cols)
    if "label_num" in cols:
        label = df[cols["label_num"]].astype(int)
    else:
        lab_col = next(cols[c] for c in ("label", "spam", "class", "category") if c in cols)
        raw = df[lab_col]
        label = raw.astype(int) if raw.dtype != object else (raw.str.strip().str.lower() == "spam").astype(int)
    return pd.DataFrame({"text": df[text_col].astype(str), "label": label})


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicates after normalisation. Returns the clean frame and the number removed."""
    key = df["text"].map(_normalise)
    keep = ~key.duplicated(keep="first")
    return df[keep].reset_index(drop=True), int((~keep).sum())


def match_size(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Stratified down-sample so both channels have the same number of messages."""
    if len(df) <= n:
        return df.reset_index(drop=True)
    sample, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return sample.reset_index(drop=True)


def split(df: pd.DataFrame, seed: int):
    """Stratified 80/10/10 train/validation/test split."""
    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_both() -> dict[str, pd.DataFrame]:
    """Load, deduplicate and equalise both channels. Prints the duplicate counts for the report."""
    sms, n_sms = deduplicate(load_sms())
    email, n_email = deduplicate(load_email())
    n = min(len(sms), len(email))
    print(f"Duplicates removed: SMS {n_sms}, email {n_email}; messages per channel: {n}")
    return {"sms": match_size(sms, n), "email": match_size(email, n)}
