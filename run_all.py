"""One command reproduces every table in results/tables/.

    python run_all.py                      # classical models only (CPU, ~1 min)
    python run_all.py --with-transformer   # adds DistilBERT (needs a GPU, e.g. Colab)
    python run_all.py --seeds 42           # quick check on one seed
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.classical import build_models, train
from src.data import load_both, split
from src.latency import median_latency_ms
from src.metrics import evaluate
from src import stats

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
MODELS = ROOT / "models"
REFERENCE = "DistilBERT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--with-transformer", action="store_true")
    ap.add_argument("--latency-sample", type=int, default=200)
    args = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    rows, preds = [], {}
    for channel, df in load_both().items():
        for seed in args.seeds:
            train_df, val_df, test_df = split(df, seed)
            models = build_models(seed)
            if args.with_transformer:
                from src.transformer import DistilBertClassifier
                models[REFERENCE] = DistilBertClassifier(seed)
            for name, model in models.items():
                if name == REFERENCE:
                    t_train = model.fit(train_df.text, train_df.label, val_df.text, val_df.label)
                    y_pred = model.predict(test_df.text)
                    model.to_cpu()
                    predict_one = lambda t, m=model: m.predict([t])
                else:
                    t_train = train(model, train_df.text, train_df.label)
                    y_pred = model.predict(list(test_df.text))
                    predict_one = lambda t, m=model: m.predict([t])
                lat = median_latency_ms(predict_one, test_df.text[: args.latency_sample])
                rows.append({"channel": channel, "seed": seed, "model": name, "train_s": t_train,
                             "latency_ms": lat, "n_train": len(train_df), "n_test": len(test_df),
                             **evaluate(test_df.label, y_pred)})
                preds[(channel, seed, name)] = (test_df.label.to_numpy(), y_pred)
                print(f"{channel:5s} seed {seed} {name:13s} F1={rows[-1]['f1_spam']:.3f} "
                      f"train={t_train:.2f}s latency={lat:.2f}ms")
                if seed == args.seeds[0] and name in ("Linear SVM", "Naive Bayes"):
                    joblib.dump(model, MODELS / f"{channel}_{name.replace(' ', '_').lower()}.joblib")
                if seed == args.seeds[0] and name == REFERENCE:
                    model.save(str(MODELS / f"{channel}_distilbert"))

    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "per_seed_metrics.csv", index=False)
    summary = res.groupby(["channel", "model"]).agg(
        f1_mean=("f1_spam", "mean"), f1_sd=("f1_spam", "std"), precision=("precision", "mean"),
        recall=("recall", "mean"), accuracy=("accuracy", "mean"),
        train_s=("train_s", "mean"), latency_ms=("latency_ms", "median")).reset_index()
    for channel in summary.channel.unique():
        m = summary.channel == channel
        base = summary.loc[m & (summary.model == "Linear SVM"), "latency_ms"].iloc[0]
        summary.loc[m, "latency_x_svm"] = summary.loc[m, "latency_ms"] / base
    summary.round(4).to_csv(TABLES / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    ref = REFERENCE if args.with_transformer else "Linear SVM"
    sig = []
    for channel in res.channel.unique():
        r = res[res.channel == channel]
        a = r[r.model == ref].sort_values("seed")
        others = [m for m in r.model.unique() if m != ref]
        for other in others:
            b = r[r.model == other].sort_values("seed")
            y, pa = preds[(channel, args.seeds[0], ref)]
            _, pb = preds[(channel, args.seeds[0], other)]
            row = {"channel": channel, "comparison": f"{ref} vs {other}",
                   "delta_f1": a.f1_spam.mean() - b.f1_spam.mean(),
                   "mcnemar_p_bonf": stats.bonferroni(stats.mcnemar_exact(y, pa, pb), len(others))}
            if len(args.seeds) > 1:
                row["corrected_t_p_bonf"] = stats.bonferroni(stats.corrected_resampled_ttest(
                    a.f1_spam, b.f1_spam, int(a.n_train.iloc[0]), int(a.n_test.iloc[0])), len(others))
                row["paired_t_p"] = stats.paired_ttest(a.f1_spam, b.f1_spam)
                row["wilcoxon_p"] = stats.wilcoxon(a.f1_spam, b.f1_spam)
                row["welch_train_time_p"] = stats.welch_greater(a.train_s, b.train_s)
            sig.append(row)
    sig = pd.DataFrame(sig)
    sig.to_csv(TABLES / "significance.csv", index=False)
    print(sig.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
