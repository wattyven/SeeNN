"""
the final, one-time evaluation of the chosen model on the test split (1,000 scans, 250 per class)

    python src/SeeNN/evaluatetest.py

uses the model, uncertainty threshold, urgent rule and targets fixed on the validation set in configs/final.yaml,
and predicts with predict.py, the same code the app uses: the raw test jpegs are standardized on the fly, so the whole
pipeline from an uploaded scan to a prediction is tested. scores with evaluatebaseline.py's own metrics.

the predictions are saved to results/<model>/predictions_test.csv the first time. later runs re-score that file
instead of predicting again, so the test set is only ever predicted once; delete the file to predict again (and say so
in the report).

writes results/test_results.csv (each metric, the urgent targets and whether they were met) and
results/figures/confusion_test_<model>.png
"""
import numpy as np
import pandas as pd
import torch

import evaluatebaseline as ev
import predict
from config import DATA_FOLDER, ROOT, load_yaml
from resnet50 import load_model
from split import CLASSES, SPLITS_CSV
from standardize import LOG_CSV

FINAL = load_yaml("configs/final.yaml")
PREDICTIONS = ev.RESULTS_FOLDER / FINAL["model"] / "predictions_test.csv"
Z = 1.96  # 95% intervals


def wilson(successes, n):
    """95% Wilson score interval for a proportion, which stays inside 0-1 even near 100%"""
    p = successes / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return centre - half, centre + half


def main():
    if FINAL["urgent_rule"] != "argmax" or FINAL["temperature_scaling"]:
        raise ValueError("this script scores argmax urgent calls on the raw probabilities, as fixed in configs/final.yaml")
    splits = pd.read_csv(SPLITS_CSV, dtype=str)
    test = splits[splits["split"] == "test"].merge(pd.read_csv(LOG_CSV, usecols=["file", "width", "height"]),
                                                   on="file", how="left").reset_index(drop=True)
    sizes = (test["width"].astype(str) + "x" + test["height"].astype(str)).to_numpy()

    if PREDICTIONS.exists():
        print(f"re-scoring results/{FINAL['model']}/{PREDICTIONS.name} (the test set was already predicted)")
        table = pd.read_csv(PREDICTIONS)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, info = load_model(ROOT / FINAL["checkpoint"], device)
        print(f"predicting {len(test):,} test scans with {FINAL['checkpoint']} (seed {info['seed']}) on {device}")
        table = predict.predict([DATA_FOLDER / f for f in test["file"]], model, device)  # rows in the order given
        table = table.drop(columns="path")
        table.insert(0, "file", test["file"])
        table.insert(1, "class", test["class"])
        table.to_csv(PREDICTIONS, index=False)
    if table["file"].tolist() != test["file"].tolist():
        raise ValueError(f"{PREDICTIONS} does not hold the test split in splits.csv order")

    true, pred = table["class"].to_numpy(), table["pred"].to_numpy()
    prob = table[[f"p_{c}" for c in CLASSES]].to_numpy()
    metrics = ev.scores(true, pred, sizes)
    metrics["ece"] = ev.ece(prob, np.array([CLASSES.index(c) for c in true]))

    # urgent targets, with 95% intervals since 500 + 500 scans leave some uncertainty
    urgent, called = np.isin(true, ev.URGENT), np.isin(pred, ev.URGENT)
    for name, hits, n in [("sensitivity", called[urgent].sum(), urgent.sum()),
                          ("specificity", (~called[~urgent]).sum(), (~urgent).sum())]:
        metrics[f"urgent_{name}_low"], metrics[f"urgent_{name}_high"] = wilson(hits, n)
        metrics[f"target_{name}"] = FINAL[f"target_{name}"]
        metrics[f"target_{name}_met"] = metrics[f"urgent_{name}"] >= FINAL[f"target_{name}"]

    # uncertainty flag: scans whose top-class probability is below the threshold go to a person for review
    flagged, wrong = prob.max(axis=1) < FINAL["uncertainty_threshold"], true != pred
    metrics.update({"uncertainty_threshold": FINAL["uncertainty_threshold"], "flagged_share": flagged.mean(),
                    "errors_flagged_share": (wrong & flagged).sum() / wrong.sum() if wrong.any() else np.nan,
                    "accuracy_flagged": (~wrong[flagged]).mean() if flagged.any() else np.nan,
                    "accuracy_unflagged": (~wrong[~flagged]).mean(),
                    # an urgent scan only counts as missed if it was called non-urgent AND not flagged for review
                    "urgent_sensitivity_with_review": (called | flagged)[urgent].mean()})

    pd.DataFrame([metrics]).round(4).T.rename(columns={0: "test"}).to_csv(ev.RESULTS_FOLDER / "test_results.csv")
    ev.confusion_figure(true, pred, ev.MODELS[FINAL["model"]], ev.FIGURES_FOLDER / f"confusion_test_{FINAL['model']}.png",
                        split="test")
    print(f"\nTEST set: {len(test):,} scans, {FINAL['checkpoint']}\n")
    for key, value in metrics.items():
        print(f"  {key:<34}{value:.4f}" if isinstance(value, float) else f"  {key:<34}{value}")
    print("\nwrote results/test_results.csv and results/figures/" + f"confusion_test_{FINAL['model']}.png")


if __name__ == "__main__":
    main()
