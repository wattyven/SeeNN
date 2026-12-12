"""
Evaluates all models on the validation split using saved predictions.

Uses macro F1 as the primary metric (equal weight for all four classes, regardless of frequency). 
Secondary metrics are accuracy, per-class F1, urgent referral sensitivity and specificity (CNV/DME), 
DME recall by scan size (512×512 vs other sizes, the shortcut identified at M3), and the expected calibration error of
the predicted probabilities (whether they can be taken at face value, which the urgent referral threshold relies on).
Each prediction is one B-scan.

Reads results/<model>/predictions_val_seed<SEED>_<SETTINGS>.csv (one per seed) for each model in MODELS, and
results/<model>/sweep.csv where a model has one (the logistic regression's train and val loss and val macro F1 for
each C tried, and which C was chosen), and the CNN's learning_check.csv and history_seed*.csv (loss on one small batch
at each step, and train and val loss at each epoch of each seed, plus each seed's training time).

Also scores each model average in AVERAGES: the probabilities of every seed of the models named, averaged per scan.

Writes results/runs.csv (per-run metrics), results/results.csv (per-model mean, with the sd across seeds when there
are several, then one row per average), and results/figures/ (a confusion matrix and error examples per model, a tuning figure from each
sweep.csv, and the learning check and loss curves from the CNN's files). The most-common-class baseline requires
no predictions file to compute and the test split is never used.

"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import RESULTS_FOLDER, ROOT  # set in config.yaml
from split import CLASSES, SEED, SPLITS_CSV
from standardize import LOG_CSV, OUTPUT_FOLDER

FIGURES_FOLDER = RESULTS_FOLDER / "figures"
# cnnbaseline_tf: the M4 CNN runs, trained before cnnbaseline.py moved from TensorFlow to PyTorch (kept for comparison)
MODELS = {"logitbaseline": "HOG + logistic regression", "cnnbaseline_tf": "small CNN (M4, TensorFlow)",
          "cnnbaseline": "small CNN (PyTorch)",
          "resnet50": "ResNet-50 (fine-tuned)", "mobilenetv3large": "MobileNetV3Large (fine-tuned)"}
# a model is scored once it writes results/<model>/predictions_val_seed<SEED>_<SETTINGS>.csv
# model averaging: each entry averages the predicted probabilities of every seed in the listed MODELS folders, then
# predicts the class with the highest average. it is one set of predictions, so it has no sd across seeds
AVERAGES = {"average: small CNN (PyTorch) x 3": ["cnnbaseline"],
            "average: ResNet-50 x 3": ["resnet50"],
            "average: MobileNet x 3": ["mobilenetv3large"],
            "average: CNN + MobileNet": ["cnnbaseline", "mobilenetv3large"],
            "average: MobileNet + ResNet-50": ["mobilenetv3large", "resnet50"],
            "average: CNN + MobileNet + ResNet-50": ["cnnbaseline", "mobilenetv3large", "resnet50"]}
URGENT = ["CNV", "DME"]
ERROR_KINDS, ERROR_EXAMPLES = 6, 4  # most common kinds of error, and random examples of each, in the errors figure
ECE_BINS = 15  # equal-width bins of predicted-class probability for the calibration error
# how the table is printed on screen: (heading, {column in results.csv: label in plain words}), in order
PRINTED = [(None, {"macro_f1": "macro F1 (primary metric)", "accuracy": "accuracy"}),
           ("F1 by class", {f"f1_{c}": c for c in CLASSES}),
           ("urgent referral (CNV or DME)", {"urgent_sensitivity": "sensitivity: urgent scans flagged urgent", 
                                             "urgent_specificity": "specificity: other scans not flagged"}),
           ("shortcut check: share of DME scans called DME", {"dme_recall_512x512": "512x512 scans", "dme_recall_other_sizes": "other sizes"}),
           ("calibration", {"ece": "expected calibration error (lower is better)"}),
           ("cost", {"minutes_per_epoch": "minutes per training pass (epoch)"})]

INK, MUTED, GRID, LINE = "#2b2b2b", "#5f6b7a", "#e3e5e8", "#2a78d6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.constrained_layout.use": True, "savefig.dpi": 200})


def read_split(name):
    """the train or val rows of splits.csv, in file order, with each scan's original size"""
    if name not in ("train", "val"):
        raise ValueError("only train and val are used before the final evaluation")
    splits = pd.read_csv(SPLITS_CSV, dtype=str)
    log = pd.read_csv(LOG_CSV, usecols=["file", "width", "height"])
    rows = splits[splits["split"] == name].merge(log, on="file", how="left")
    rows["size"] = rows["width"].astype(str) + "x" + rows["height"].astype(str)
    return rows.drop(columns=["width", "height"]).reset_index(drop=True)


def confusion(true, pred):
    """counts of each true class (rows) predicted as each class (columns), from class indices"""
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(cm, (true, pred), 1)
    return cm


def f1_per_class(cm):
    """F1 = 2TP / (2TP + FP + FN) of each class, 0 for a class that is never predicted"""
    tp = np.diag(cm)
    denominator = cm.sum(axis=0) + cm.sum(axis=1)
    return np.divide(2 * tp, denominator, out=np.zeros(len(tp)), where=denominator > 0)


def macro_f1(cm):
    return f1_per_class(cm).mean()


def ece(prob, true):
    """expected calibration error: scans are grouped into ECE_BINS bins by the probability of their predicted class,
    and in each bin the average probability is compared with the share of scans predicted correctly. the gaps are
    averaged, weighted by each bin's number of scans. 0 means the probabilities can be taken at face value
    (of the scans given 0.9, 90% are right). prob has one column per class in CLASSES order, true is class indices"""
    confidence, correct = prob.max(axis=1), prob.argmax(axis=1) == true
    bins = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)  # a probability of exactly 1 goes in the top bin
    return sum((bins == b).mean() * abs(confidence[bins == b].mean() - correct[bins == b].mean())
               for b in range(ECE_BINS) if (bins == b).any())


def scores(true, pred, sizes):
    """every metric in the results table, from arrays of true and predicted class names and original scan sizes"""
    cm = confusion([CLASSES.index(c) for c in true], [CLASSES.index(c) for c in pred])
    urgent, called = np.isin(true, URGENT), np.isin(pred, URGENT)
    dme = true == "DME"
    return {"macro_f1": macro_f1(cm), "accuracy": (true == pred).mean(),
            **{f"f1_{c}": f for c, f in zip(CLASSES, f1_per_class(cm))},
            "urgent_sensitivity": called[urgent].mean(), "urgent_specificity": (~called[~urgent]).mean(),
            "dme_recall_512x512": (pred[dme & (sizes == "512x512")] == "DME").mean(),
            "dme_recall_other_sizes": (pred[dme & (sizes != "512x512")] == "DME").mean()}


def summary_table(runs):
    """one row per model with each metric's mean and the standard deviation across seeds when there are several"""
    rows = []
    for model, group in runs.groupby("model", sort=False):
        # seeds: the number of runs, or for an average the number of models averaged
        row = {"model": model, "seeds": group["seeds"].iloc[0] if group["seeds"].iloc[0] else "none, no training"}
        for metric in [c for c in runs.columns if c not in ("model", "seeds", "file")]:
            if group[metric].isna().all():  # only CNN is saving training time, remove if added for logit
                row[metric] = "-"
                continue
            mean, sd = group[metric].mean(), group[metric].std()
            digits = 1 if metric == "minutes_per_epoch" else 3
            row[metric] = f"{mean:.{digits}f} ± {sd:.{digits}f}" if len(group) > 1 else f"{mean:.{digits}f}"
        rows.append(row)
    return pd.DataFrame(rows)


def print_table(table, scans):
    """results table with one column per model"""
    models = table["model"].tolist()
    table = table.set_index("model").astype(str).replace("none, no training", "no training")
    rows = [("runs (one per seed), or models averaged", "seeds")]
    for heading, metrics in PRINTED:
        if heading:
            rows += [("", None), (heading, None)]
        rows += [(("  " if heading else "") + label, column) for column, label in metrics.items()]
    label_width = max(len(label) for label, _ in rows)
    widths = [max(len(model), *map(len, table.loc[model])) for model in models]
    print(f"validation set ONLY: {scans:,} scans\n")
    print(" " * label_width + "".join(f"   {model:>{w}}" for model, w in zip(models, widths)))
    for label, column in rows:
        cells = "".join(f"   {table.loc[model, column]:>{w}}" for model, w in zip(models, widths)) if column else ""
        print(f"{label:<{label_width}}{cells}".rstrip())
    print("\nscores run from 0 to 1 where higher is better, except the calibration error. models with several runs will "
          "show the mean ± sd across seeds.")


# figures (saved to results/figures/)

def confusion_figure(true, pred, name, path, split="val"):
    cm = confusion([CLASSES.index(c) for c in true], [CLASSES.index(c) for c in pred])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, values, text, title in [(axes[0], cm, "{:,.0f}", f"(a) {split} scans"),
                                    (axes[1], 100 * cm / cm.sum(axis=1, keepdims=True), "{:.1f}%",
                                     "(b) share of each true class (%)")]:
        ax.imshow(values, cmap="Blues", vmin=0)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, text.format(values[i, j]), ha="center", va="center",
                        color="white" if values[i, j] > 0.55 * values.max() else INK)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set(xlabel="predicted class", ylabel="true class", title=title)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(f"{name}: {split} confusion matrix, macro F1 {macro_f1(cm):.3f}")
    fig.savefig(path)
    plt.close(fig)


def errors_figure(predictions, name, path, split="val"):
    """random val scans as standardized from the most common kinds of error"""
    wrong = predictions[predictions["class"] != predictions["pred"]]
    kinds = wrong.groupby(["class", "pred"]).size().sort_values(ascending=False).head(ERROR_KINDS)
    fig, axes = plt.subplots(len(kinds), ERROR_EXAMPLES, figsize=(7.2, 1.95 * len(kinds)), squeeze=False)
    for row_axes, ((true, pred), count) in zip(axes, kinds.items()):
        examples = wrong[(wrong["class"] == true) & (wrong["pred"] == pred)]
        examples = examples.sample(min(ERROR_EXAMPLES, len(examples)), random_state=SEED)
        for ax, (_, row) in zip(row_axes, examples.iterrows()):
            with Image.open(OUTPUT_FOLDER / row["output"]) as image:
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"p({pred}) {row[f'p_{pred}']:.2f}, {row['size']}", fontsize=7)
        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(f"true {true}\npredicted {pred}\n({count:,} scans)")
    fig.suptitle(f"{name}: random {split} scans from the {len(kinds)} most common errors\n"
                 "each titled with the probability given to the wrong class and the original scan size")
    fig.savefig(path)
    plt.close(fig)


def tuning_figure(sweep, chosen, path):
    """the logistic regression's train and val loss, and val macro F1, against C. drawn with one quantity per axis, so two panels"""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for column, label, color in [("train_weighted_log_loss", "train", MUTED), ("val_weighted_log_loss", "val", LINE)]:
        ax_a.plot(sweep["C"], sweep[column], color=color, linewidth=2, marker="o", markersize=4, label=label)
    ax_a.set(ylabel="class-weighted log loss", title="(a) loss: val rises once C lets the model overfit")
    ax_a.legend(frameon=False)
    ax_b.plot(sweep["C"], sweep["val_macro_f1"], color=LINE, linewidth=2, marker="o", markersize=4)
    ax_b.set(ylabel="val macro F1", title="(b) val macro F1, the primary metric")
    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.set_xticks(sweep["C"], [f"{c:g}" for c in sweep["C"]])
        ax.minorticks_off()
        ax.set_xlabel("C (inverse regularization strength, log scale)")
        ax.axvline(chosen, color=INK, linestyle="--", linewidth=1)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"HOG + logistic regression: tuning C on val (dashed: chosen C = {chosen:g})")
    fig.savefig(path)
    plt.close(fig)


def learning_check_figure(check, name, path):
    """training loss at each step on one small batch, log scale so the approach to zero stays visible"""
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    ax.plot(check["step"], check["loss"], color=LINE, linewidth=2)
    ax.set_yscale("log")
    ax.set(xlabel="training step (the same batch every step)", ylabel="cross-entropy loss (log scale)")
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.suptitle(f"{name}: learning check on {check['total'].iloc[0]} training scans, no dropout\n"
                 f"final loss {check['loss'].iloc[-1]:.5f}, {check['correct'].iloc[0]} of "
                 f"{check['total'].iloc[0]} predicted correctly (training mode)")
    fig.savefig(path)
    plt.close(fig)


def loss_curves_figure(histories, name, path):
    """train and val loss at each epoch, one panel per seed, with the epoch whose weights were kept dashed"""
    fig, axes = plt.subplots(1, len(histories), figsize=(7.2, 2.8), sharey=True, squeeze=False)
    for ax, (seed, history) in zip(axes[0], histories.items()):
        for column, label, color in [("loss", "train", MUTED), ("val_loss", "val", LINE)]:
            ax.plot(history["epoch"], history[column], color=color, linewidth=2, marker="o", markersize=3, label=label)
        chosen = history.loc[history["chosen"], "epoch"].iloc[0]
        ax.axvline(chosen, color=INK, linestyle="--", linewidth=1)
        ax.set(xlabel="epoch", title=f"seed {seed}: kept epoch {chosen}")
        ax.set_xticks(history["epoch"].iloc[::2])  # every other epoch, so two-digit epochs don't run together
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("class-weighted cross-entropy")
    axes[0][0].legend(frameon=False)
    fig.suptitle(f"{name}: train and val loss per epoch\ndashed: lowest val loss, whose weights were kept")
    fig.savefig(path)
    plt.close(fig)


def main():
    FIGURES_FOLDER.mkdir(parents=True, exist_ok=True)
    val = read_split("val")
    true, sizes = val["class"].to_numpy(), val["size"].to_numpy()
    most_common = read_split("train")["class"].mode()[0]
    runs = [{"model": f"most common class ({most_common})", "seeds": 0, "file": "",
             **scores(true, np.full(len(val), most_common), sizes)}]
    probabilities = {}  # each folder's predicted probabilities, one (scans x classes) array per seed, for AVERAGES

    for folder, name in MODELS.items():
        files = sorted((RESULTS_FOLDER / folder).glob("predictions_val*.csv"))
        for k, path in enumerate(files):
            predictions = pd.read_csv(path, dtype={"size": str})
            if predictions["file"].tolist() != val["file"].tolist():
                raise ValueError(f"{path} does not hold the val split in splits.csv order")
            predictions["output"] = val["output"]
            # training time per epoch, from the timer in cnnbaseline.py's train(): it times model.fit and saves the
            # total in the train_minutes column of history_seed<SEED>_<SETTINGS>.csv
            # finetuned.py times its two stages separately (stage_minutes), so its total is the sum of the stages
            # the history file shares its seed and settings with this predictions file, so only the start of the name differs
            history = path.with_name(path.name.replace("predictions_val", "history"))
            if history.exists():  # the logistic regression saves no history
                epochs = pd.read_csv(history)  # one row per epoch run before early stopping
                if "stage_minutes" in epochs:
                    minutes = epochs.groupby("stage")["stage_minutes"].first().sum()
                else:
                    minutes = epochs["train_minutes"].iloc[0]
                # total minutes / epochs run. each epoch includes its validation pass, the first epoch also builds the data cache
                minutes_per_epoch = minutes / len(epochs)
            else:
                minutes_per_epoch = np.nan
            prob = predictions[[f"p_{c}" for c in CLASSES]].to_numpy()
            probabilities.setdefault(folder, []).append(prob)
            runs.append({"model": name, "seeds": len(files), "file": path.relative_to(ROOT).as_posix(),
                         **scores(true, predictions["pred"].to_numpy(), sizes),
                         "ece": ece(prob, [CLASSES.index(c) for c in true]),
                         "minutes_per_epoch": minutes_per_epoch})
            if k == 0:  # figures from the first seed
                confusion_figure(true, predictions["pred"].to_numpy(), name, FIGURES_FOLDER / f"confusion_{folder}.png")
                errors_figure(predictions, name, FIGURES_FOLDER / f"errors_{folder}.png")
        sweep_file = RESULTS_FOLDER / folder / "sweep.csv"
        if sweep_file.exists():
            sweep = pd.read_csv(sweep_file)
            chosen = sweep.loc[sweep["chosen"], "C"].iloc[0]
            tuning_figure(sweep, chosen, FIGURES_FOLDER / f"tuning_{folder}.png")
        check_file = RESULTS_FOLDER / folder / "learning_check.csv"
        if check_file.exists():
            learning_check_figure(pd.read_csv(check_file), name, FIGURES_FOLDER / f"learning_check_{folder}.png")
        history_files = sorted((RESULTS_FOLDER / folder).glob("history_seed*.csv"))
        if history_files:
            histories = {path.stem.split("_")[1].removeprefix("seed"): pd.read_csv(path) for path in history_files}
            loss_curves_figure(histories, name, FIGURES_FOLDER / f"loss_curves_{folder}.png")

    for name, folders in AVERAGES.items():
        if not all(folder in probabilities for folder in folders):  # skipped until every model in it has predictions
            continue
        members = [prob for folder in folders for prob in probabilities[folder]]
        prob = np.mean(members, axis=0)  # every file holds the val scans in the same order (checked above)
        runs.append({"model": name, "seeds": len(members), "file": " + ".join(folders),
                     **scores(true, np.array(CLASSES)[prob.argmax(axis=1)], sizes),
                     "ece": ece(prob, [CLASSES.index(c) for c in true]), "minutes_per_epoch": np.nan})

    runs = pd.DataFrame(runs)
    runs.round(4).to_csv(RESULTS_FOLDER / "runs.csv", index=False)
    table = summary_table(runs)
    table.to_csv(RESULTS_FOLDER / "results.csv", index=False, encoding="utf-8-sig")  # utf-8-sig so Excel properly displays ±
    averaged = table["model"].isin(AVERAGES)
    print_table(table[~averaged], len(val))
    print("\nmodel averaging: probabilities averaged over every seed of the models named\n")
    print_table(table[averaged], len(val))
    print(f"\nwrote results/runs.csv, results/results.csv and {len(list(FIGURES_FOLDER.glob('*.png')))} figures in "
          "results/figures/")


if __name__ == "__main__":
    main()
