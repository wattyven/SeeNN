"""
compares every model on the test split (1,000 scans, 250 per class), with the same metrics as on val

    python src/SeeNN/evaluatetest.py     (once: the final model, its targets and uncertainty flag)
    python src/SeeNN/comparetest.py      (every model in the comparison)

each model sees the test scans prepared as for its reported val results (checked on val before the test set was used):
- small CNN: the standardized PNGs in data/OCT_standardized it was trained on, normalized with the training split's stats
- HOG + logistic regression: the raw jpegs standardized by standardize.py as it is now (through predict.load_scan),
  which is how the PNGs of its reported run were made
- the final model's other seeds: predict.py, like the app's seed in evaluatetest.py and the app

YOU NEED A MODEL'S CHECKPOINT FILE TO SCORE IT. a seed of the final model whose
checkpoint is missing, or was trained with other settings than configs/resnet50.yaml, is left out.

writes results/test_runs.csv (one row per model and seed), results/test_comparison.csv (mean ± sd across seeds, with the
val macro F1 over the same seeds beside it) and results/figures/errors_test_<model>.png (the app's seed's errors)
"""
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"  # the small CNN was trained and validated with Keras 3 on PyTorch

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.feature import hog

sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))  # logitbaseline, resnet50
import evaluatebaseline as ev
import logitbaseline
import predict
import resnet50
from config import CHECKPOINTS_FOLDER, DATA_FOLDER, OUTPUT_FOLDER, ROOT, load_yaml, run_config
from split import CLASSES, SPLITS_CSV
from standardize import LOG_CSV

FINAL = load_yaml("configs/final.yaml")
COLUMNS = [f"p_{c}" for c in CLASSES]


def saved_or_predicted(path, probabilities, test):
    """a model's test predictions: from path if the test set was already predicted (it is predicted only once),
    otherwise from probabilities(test), an array (scans x classes) in CLASSES order, saved to path"""
    if path.exists():
        table = pd.read_csv(path)
    else:
        prob = probabilities(test)
        table = test[["file", "class"]].copy()
        table["pred"] = np.array(CLASSES)[prob.argmax(axis=1)]
        table[COLUMNS] = prob.round(6)
        table.to_csv(path, index=False, lineterminator="\n")
        print(f"  predicted the test set: {path.relative_to(ROOT).as_posix()}", flush=True)
    if table["file"].tolist() != test["file"].tolist():
        raise ValueError(f"{path} does not hold the test split in splits.csv order")
    return table


def hog_probabilities(test):
    """HOG + logistic regression, with logitbaseline.py's settings and saved model. its reported run read PNGs written
    by standardize.py as it is now, so the raw jpegs are standardized that way before the same HOG as hog_features"""
    fitted, settings = joblib.load(logitbaseline.CHECKPOINT), logitbaseline.SETTINGS
    size = settings["hog_size"]

    def features(file):
        image = Image.fromarray(predict.load_scan(DATA_FOLDER / file)).resize((size, size), Image.Resampling.BOX)
        return hog(np.asarray(image, dtype=np.float32) / 255, orientations=settings["orientations"],
                   pixels_per_cell=(settings["pixels_per_cell"],) * 2, cells_per_block=(settings["cells_per_block"],) * 2,
                   feature_vector=True).astype(np.float32)

    return fitted["model"].predict_proba(fitted["scaler"].transform(np.stack([features(f) for f in test["file"]])))


def cnn_probabilities(seed):
    """one seed of the small CNN, as in cnnbaseline.py and pipeline.py: the standardized PNGs, normalized with the
    training split's pixel mean and std (norm_stats.csv, written by pipeline.py)"""
    def probabilities(test):
        import keras  # only once KERAS_BACKEND is set

        def png(output):
            with Image.open(OUTPUT_FOLDER / output) as image:
                return np.asarray(image.convert("L"), dtype=np.float32)

        stats = pd.read_csv(DATA_FOLDER / "norm_stats.csv").iloc[0]
        x = ((np.stack([png(o) for o in test["output"]])[..., None] - stats["mean"]) / stats["std"]).astype(np.float32)
        model = keras.saving.load_model(CHECKPOINTS_FOLDER / f"cnnbaseline_seed{seed}.keras")
        return model.predict(x, batch_size=64, verbose=0)
    return probabilities


def resnet_probabilities(checkpoint):
    """another seed of the final model, predicted through predict.py from the raw jpegs"""
    def probabilities(test):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = resnet50.load_model(checkpoint, device)
        return predict.predict([DATA_FOLDER / f for f in test["file"]], model, device)[COLUMNS].to_numpy()
    return probabilities


def final_model_seeds(val):
    """[(seed, test predictions file, checkpoint)] for each seed in configs/resnet50.yaml that can be scored, and the
    seeds that cannot. the app's seed has the best val macro F1 (resnet50.py copies that seed to resnet50_best.pt), and
    its predictions are evaluatetest.py's. another seed needs its saved test predictions, or
    checkpoints/resnet50_seed<SEED>.pt trained with the settings in configs/resnet50.yaml"""
    folder, runs = ev.RESULTS_FOLDER / FINAL["model"], val[val["model"] == ev.MODELS[FINAL["model"]]]
    app_seed = int(runs.loc[runs["macro_f1"].idxmax(), "seed"])
    if (ROOT / FINAL["checkpoint"]).exists() and resnet50.load_model(ROOT / FINAL["checkpoint"])[1]["seed"] != app_seed:
        raise ValueError(f"{FINAL['checkpoint']} is not seed {app_seed}, the seed with the best val macro F1")
    if not (folder / "predictions_test.csv").exists():
        raise SystemExit("run src/SeeNN/evaluatetest.py first: it predicts the test set with the app's seed")
    seeds, missing = [(app_seed, folder / "predictions_test.csv", None)], []
    for seed in resnet50.SEEDS:
        saved, checkpoint = folder / f"predictions_test_seed{seed}.csv", CHECKPOINTS_FOLDER / f"resnet50_seed{seed}.pt"
        if seed == app_seed:
            continue
        if saved.exists() or (checkpoint.exists()
                              and resnet50.load_model(checkpoint)[1].get("settings") == resnet50.SETTINGS):
            seeds.append((seed, saved, checkpoint))
        else:
            missing.append(seed)  # e.g. a checkpoint of a tuning run with other settings
    return sorted(seeds), missing


def main():
    splits = pd.read_csv(SPLITS_CSV, dtype=str)
    test = splits[splits["split"] == "test"].merge(pd.read_csv(LOG_CSV, usecols=["file", "width", "height"]),
                                                   on="file", how="left").reset_index(drop=True)
    sizes = (test["width"].astype(str) + "x" + test["height"].astype(str)).to_numpy()
    true, labels = test["class"].to_numpy(), [CLASSES.index(c) for c in test["class"]]
    val = pd.read_csv(ev.RESULTS_FOLDER / "runs.csv")  # each val run's metrics, written by evaluatebaseline.py
    val["seed"] = val["file"].fillna("").str.extract(r"seed(\d+)", expand=False).astype(float)
    most_common = ev.read_split("train")["class"].mode()[0]  # as on val
    seeds, missing = final_model_seeds(val)

    models = [(f"most common class ({most_common})", None, None),
              (ev.MODELS["logitbaseline"], None,
               lambda: saved_or_predicted(ev.RESULTS_FOLDER / "logitbaseline" / "predictions_test.csv",
                                          hog_probabilities, test))]
    models += [(ev.MODELS["cnnbaseline"], seed,
                lambda seed=seed: saved_or_predicted(ev.RESULTS_FOLDER / "cnnbaseline" / f"predictions_test_seed{seed}.csv",
                                                     cnn_probabilities(seed), test))
               for seed in run_config("cnnbaseline")["seeds"]]
    models += [(ev.MODELS[FINAL["model"]], seed,
                lambda saved=saved, checkpoint=checkpoint: saved_or_predicted(saved, resnet_probabilities(checkpoint), test))
               for seed, saved, checkpoint in seeds]

    runs = []
    for name, seed, predictions in models:
        same = val[val["model"] == name]
        if seed is not None:
            same = same[same["seed"] == seed]
        if predictions is None:  # the most common class: no probabilities, so no calibration error (as on val)
            pred, ece = np.full(len(test), most_common), np.nan
        else:
            table = predictions()
            pred, ece = table["pred"].to_numpy(), ev.ece(table[COLUMNS].to_numpy(), labels)
        runs.append({"model": name, "seed": seed, **ev.scores(true, pred, sizes), "ece": ece,
                     "val_macro_f1": same["macro_f1"].iloc[0] if len(same) else np.nan})
    runs = pd.DataFrame(runs)
    runs.insert(1, "seeds", runs.groupby("model")["model"].transform("size"))  # runs per model
    runs.loc[runs["model"] == models[0][0], "seeds"] = 0  # the most common class: no training
    runs.round(4).to_csv(ev.RESULTS_FOLDER / "test_runs.csv", index=False, lineterminator="\n")

    table = ev.summary_table(runs.drop(columns="seed"))
    first = ["model", "seeds", "macro_f1", "val_macro_f1"]
    table = table[first + [c for c in table if c not in first]]
    table.to_csv(ev.RESULTS_FOLDER / "test_comparison.csv", index=False, encoding="utf-8-sig",  # ± shows in Excel
                 lineterminator="\n")

    # the app's seed: random scans from its most common kinds of error, and every kind with its count
    final = pd.read_csv(ev.RESULTS_FOLDER / FINAL["model"] / "predictions_test.csv")
    ev.errors_figure(final.assign(output=test["output"], size=sizes), ev.MODELS[FINAL["model"]],
                     ev.FIGURES_FOLDER / f"errors_test_{FINAL['model']}.png", split="test")
    wrong = final[final["class"] != final["pred"]]
    kinds = wrong.groupby(["class", "pred"]).size().sort_values(ascending=False)

    print("\nTEST set, every model (mean ± sd across seeds; val macro F1 over the same seeds)\n")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table.to_string(index=False))
    print(f"\n{ev.MODELS[FINAL['model']]}, app's seed, errors by kind ({len(wrong)} in all): "
          + ", ".join(f"{t} called {p} {n}" for (t, p), n in kinds.items()))
    if missing:
        print(f"\nleft out: {ev.MODELS[FINAL['model']]} seeds {missing}, which have no checkpoint trained with the "
              "settings in configs/resnet50.yaml (checkpoints/resnet50_seed<SEED>.pt)")
    print(f"\nwrote results/test_runs.csv, results/test_comparison.csv and "
          f"results/figures/errors_test_{FINAL['model']}.png")


if __name__ == "__main__":
    main()
