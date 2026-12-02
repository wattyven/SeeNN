"""
transfer learning: ImageNet-pretrained ResNet-50 (torchvision), fine-tuned end to end on the standardized scans

The pretrained network keeps every layer except the last: its 1000-class layer is replaced by dropout and a new layer
for the 4 classes. Each 248x248 grayscale scan (0-255) is copied into the 3 colour channels the pretrained weights expect
and normalized with ImageNet's channel means and stds. That happens inside the model (ResNet50Scans), so the saved
weights carry their own preprocessing and predict.py only has to standardize a raw scan the way standardize.py does.

Trained like the small CNN so the two compare fairly: same splits, class-weighted cross-entropy with the same weights (so
each class counts equally and the loss is trained for macro F1), early stopping on class-weighted val loss with patience 3
keeping the best epoch's weights, and three seeds. What differs, all set in configs/resnet50.yaml: AdamW at a lower
learning rate with cosine decay (the pretrained weights only need adjusting), random left-right flips, and mixed
precision on the GPU. cuDNN picks the fastest kernels rather than deterministic ones, so reruns differ slightly.

Saves per-epoch history and val predictions to results/resnet50/ in the same format as cnnbaseline.py, so
evaluatebaseline.py scores it alongside the other models. Saves each seed's best weights to checkpoints/resnet50_seed<SEED>.pt
and copies the seed with the best val macro F1 to checkpoints/resnet50_best.pt (load either with load_model, or run
predict.py). While a seed trains, checkpoints/resnet50_seed<SEED>_inprogress.pt is rewritten after every epoch, so a
run that is cut off resumes from its last finished epoch. With backup=<folder> (e.g. on Google Drive), those files and
results/resnet50/ are copied there after every epoch and copied back at the start of the next run.

Run from notebooks/03_resnet50.ipynb on Colab, or: python src/SeeNN/models/resnet50.py [--backup FOLDER]
Runs evaluatebaseline.py at the end for the results table and figures.
"""
import argparse
import math
import os
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/SeeNN, for the modules below
import evaluatebaseline
from config import BATCH_SIZE, CHECKPOINTS_FOLDER, CROP_HEIGHT, IMAGE_SIZE, OUTPUT_FOLDER, ROOT, run_config
from split import CLASSES  # from previous milestone

NAME = "resnet50"
RESULTS = evaluatebaseline.RESULTS_FOLDER / NAME
ARRAYS = OUTPUT_FOLDER.with_name(OUTPUT_FOLDER.name + "_arrays")  # data/OCT_standardized_arrays/, decoded scans
BEST_CHECKPOINT = CHECKPOINTS_FOLDER / f"{NAME}_best.pt"
RUN = run_config(NAME)  # configs/resnet50.yaml
SEEDS = RUN["seeds"]
SETTINGS = {name: RUN[name] for name in
            ("weights", "dropout", "learning_rate", "weight_decay", "max_epochs", "patience", "hflip")}
SETTINGS["batch_size"] = RUN.get("batch_size") or BATCH_SIZE
# every setting above goes into the predictions file's name, so a file is only reused by the settings that made it
TAG = (f"in{IMAGE_SIZE}_{SETTINGS['weights'].lower()}_drop{SETTINGS['dropout']:g}"
       f"_adamw{SETTINGS['learning_rate']:g}_wd{SETTINGS['weight_decay']:g}_cosine_batch{SETTINGS['batch_size']}"
       f"_ep{SETTINGS['max_epochs']}_pat{SETTINGS['patience']}{'_hflip' if SETTINGS['hflip'] else ''}")

IMAGENET_MEAN = (0.485, 0.456, 0.406)  # what the pretrained weights were trained with, per colour channel
IMAGENET_STD = (0.229, 0.224, 0.225)
EVAL_BATCH = 256  # no gradients, so larger batches fit
THREADS = max(2, os.cpu_count() or 2)  # PNG decoding releases the GIL, so threads are enough
CHECKPOINT_FORMAT = "SeeNN ResNet50Scans v1"


# the model

class ResNet50Scans(nn.Module):
    """ResNet-50 for standardized scans: takes (N, 1, H, W) grayscale pixel values 0-255 (any dtype) and returns logits
    for CLASSES. the grayscale channel is broadcast to 3 channels while normalizing with ImageNet's stats"""

    def __init__(self, dropout=0.0, weights=None):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights[weights] if weights else None  # None: random, e.g. before loading
        self.net = torchvision.models.resnet50(weights=weights)
        self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.net.fc.in_features, len(CLASSES)))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255)
        self.channels_last = False  # faster on recent GPUs with mixed precision; set by train(), not saved

    def forward(self, x):
        x = (x.float() - self.mean) / self.std  # (N, 1, H, W) -> (N, 3, H, W)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return self.net(x)


def load_model(path=BEST_CHECKPOINT, device="cpu"):
    """a trained model from a checkpoint saved by this script, in eval mode, and the checkpoint's metadata"""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a checkpoint saved by models/resnet50.py")
    model = ResNet50Scans()
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), {k: v for k, v in checkpoint.items() if k != "state_dict"}


# data

def arrays(split):
    """(uint8 array (scans, H, W) memory-mapped from disk, int64 labels) for train or val, in splits.csv order.
    the PNGs are decoded the first time and saved to ARRAYS, then reused while the split's file list stays the same"""
    rows = evaluatebaseline.read_split(split)  # refuses the test split
    outputs = rows["output"].tolist()
    labels = rows["class"].map(CLASSES.index).to_numpy(np.int64)
    path, index = ARRAYS / f"{split}.npy", ARRAYS / f"{split}_files.txt"
    if path.exists() and index.exists() and index.read_text(encoding="utf-8").split("\n") == outputs:
        return np.load(path, mmap_mode="r"), labels

    ARRAYS.mkdir(parents=True, exist_ok=True)
    print(f"decoding {len(outputs):,} {split} scans into {path.relative_to(ROOT).as_posix()} (once)", flush=True)
    started = time.perf_counter()
    partial = ARRAYS / f"{split}.partial.npy"
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=(len(outputs), IMAGE_SIZE, IMAGE_SIZE))

    def decode(i):
        with Image.open(OUTPUT_FOLDER / outputs[i]) as image:
            pixels = np.asarray(image.convert("L"))
        if pixels.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"{outputs[i]} is {pixels.shape}, expected {IMAGE_SIZE}x{IMAGE_SIZE}: rerun standardize.py")
        out[i] = pixels

    with ThreadPoolExecutor(THREADS) as pool:
        for done, _ in enumerate(pool.map(decode, range(len(outputs))), start=1):
            if done % 20000 == 0:
                print(f"  {done:,} of {len(outputs):,} ({time.perf_counter() - started:.0f} s)", flush=True)
    out.flush()
    del out  # closes the file so it can be renamed
    os.replace(partial, path)  # only complete arrays get the final name
    index.write_text("\n".join(outputs), encoding="utf-8")
    print(f"  done in {time.perf_counter() - started:.0f} s ({path.stat().st_size / 1e9:.1f} GB)", flush=True)
    return np.load(path, mmap_mode="r"), labels


def batches(images, labels, order, batch_size):
    """(uint8 images (n, 1, H, W), int64 labels) as CPU tensors, taking the scans in order"""
    for start in range(0, len(order), batch_size):
        index = np.sort(order[start:start + batch_size])  # sorted reads are faster; order within a batch doesn't matter
        x = torch.from_numpy(images[index]).unsqueeze(1)
        y = torch.from_numpy(labels[index])
        if torch.cuda.is_available():
            x, y = x.pin_memory(), y.pin_memory()  # lets the copy to the GPU overlap with computation
        yield x, y


def prefetch(iterable, depth=4):
    """runs a generator in a background thread, a few items ahead, so slicing batches overlaps with the GPU"""
    items, done = queue.Queue(depth), object()

    def work():
        try:
            for item in iterable:
                items.put(item)
        except BaseException as error:  # handed to the main thread below
            items.put(error)
        items.put(done)

    threading.Thread(target=work, daemon=True).start()
    while (item := items.get()) is not done:
        if isinstance(item, BaseException):
            raise item
        yield item


# training

def amp_dtype(device):
    """bfloat16 on GPUs that support it natively (A100, L4), float16 otherwise (T4), none on the CPU"""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def autocast(device, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype or torch.float32, enabled=dtype is not None)


def class_weights(labels, device):
    """one weight per class so each counts equally in the loss, averaging 1 over the split (as in cnnbaseline.py)"""
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=labels)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def weighted_loss(logits, y, weights, reduction="mean"):
    """class-weighted cross-entropy, averaged over scans like keras' sample weights (not divided by the weights' sum)"""
    losses = F.cross_entropy(logits.float(), y, reduction="none") * weights[y]
    return losses.mean() if reduction == "mean" else losses.sum()


def learning_rate(epoch):
    """cosine decay from learning_rate at the first epoch towards 0 at max_epochs"""
    return SETTINGS["learning_rate"] * 0.5 * (1 + math.cos(math.pi * epoch / SETTINGS["max_epochs"]))


def train_epoch(model, optimizer, scaler, data, weights, order, device, dtype, epoch):
    """one pass over train in the given order. returns the class-weighted loss and accuracy, averaged over the pass
    in training mode (as keras reports them)"""
    model.train()
    images, labels = data
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    steps = math.ceil(len(order) / SETTINGS["batch_size"])
    report = {round(steps * share) for share in (0.25, 0.5, 0.75)}
    started = time.perf_counter()
    for step, (x, y) in enumerate(prefetch(batches(images, labels, order, SETTINGS["batch_size"])), start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if SETTINGS["hflip"]:
            flip = torch.rand(len(x), device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        with autocast(device, dtype):
            logits = model(x)
        loss = weighted_loss(logits, y, weights)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach() * len(y)
        correct += (logits.argmax(1) == y).sum()
        if step in report:
            print(f"    epoch {epoch}: {100 * step / steps:.0f}% of {steps:,} batches "
                  f"({(time.perf_counter() - started) / 60:.1f} min)", flush=True)
    return (total_loss / len(order)).item(), (correct / len(order)).item()


@torch.no_grad()
def evaluate(model, data, weights, device, dtype):
    """class-weighted loss, accuracy and class probabilities (scans x classes) over a whole split, in eval mode"""
    model.eval()
    images, labels = data
    total_loss, probs = 0.0, []
    for x, y in prefetch(batches(images, labels, np.arange(len(labels)), EVAL_BATCH)):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device, dtype):
            logits = model(x)
        total_loss += weighted_loss(logits, y, weights, reduction="sum").item()
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
    probs = torch.cat(probs).numpy()
    return total_loss / len(labels), float((probs.argmax(1) == labels).mean()), probs


def predictions_path(seed):
    return RESULTS / f"predictions_val_seed{seed}_{TAG}.csv"


def history_path(seed):
    return RESULTS / f"history_seed{seed}_{TAG}.csv"


def checkpoint_path(seed):
    return CHECKPOINTS_FOLDER / f"{NAME}_seed{seed}.pt"


def in_progress_path(seed):
    return CHECKPOINTS_FOLDER / f"{NAME}_seed{seed}_inprogress.pt"


def save_atomic(obj, path):
    """torch.save to a temporary name first, so a run cut off mid-save never leaves a half-written file"""
    partial = path.with_name(path.name + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, partial)
    os.replace(partial, path)


def train(seed, train_data, val_data, device, backup=None):
    """fine-tunes one model, keeping the weights from the epoch with the lowest class-weighted val loss.
    returns (best weights, per-epoch history, val probabilities from the best epoch)"""
    torch.manual_seed(seed)  # the new layer's starting weights and dropout
    np.random.seed(seed)
    dtype = amp_dtype(device)
    model = ResNet50Scans(SETTINGS["dropout"], weights=SETTINGS["weights"]).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        model.channels_last = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"],
                                  weight_decay=SETTINGS["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)  # only float16 needs loss scaling
    train_weights = class_weights(train_data[1], device)  # from each split's own class counts, as in cnnbaseline.py
    val_weights = class_weights(val_data[1], device)

    state = {"tag": TAG, "epoch": 0, "history": [], "best_loss": math.inf, "best_state": None, "best_probs": None,
             "bad_epochs": 0}
    resume = in_progress_path(seed)
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)  # load_state_dict moves them to the GPU
        if saved["state"]["tag"] == TAG:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            if saved["scaler"] and scaler.is_enabled():  # empty if saved on a bfloat16 GPU; Colab may switch GPU type
                scaler.load_state_dict(saved["scaler"])
            state = saved["state"]
            print(f"  resuming seed {seed} after epoch {state['epoch']} (from {resume.name})", flush=True)
        else:
            print(f"  ignoring {resume.name}: it was saved with other settings", flush=True)

    for epoch in range(state["epoch"], SETTINGS["max_epochs"]):
        if state["bad_epochs"] >= SETTINGS["patience"]:
            break  # stopped early before the run was cut off
        lr = learning_rate(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        started = time.perf_counter()
        order = np.random.default_rng([seed, epoch]).permutation(len(train_data[1]))  # same order if resumed
        loss, accuracy = train_epoch(model, optimizer, scaler, train_data, train_weights, order, device, dtype,
                                     epoch + 1)
        val_loss, val_accuracy, probs = evaluate(model, val_data, val_weights, device, dtype)
        val_true = val_data[1]
        val_f1 = float(evaluatebaseline.macro_f1(evaluatebaseline.confusion(val_true, probs.argmax(1))))
        minutes = (time.perf_counter() - started) / 60
        state["history"].append({"epoch": epoch + 1, "accuracy": accuracy, "loss": loss, "val_accuracy": val_accuracy,
                                 "val_loss": val_loss, "val_macro_f1": val_f1, "learning_rate": lr,
                                 "epoch_minutes": minutes})
        if val_loss < state["best_loss"]:  # strictly lower, as in keras' EarlyStopping
            state["best_loss"], state["bad_epochs"] = val_loss, 0
            state["best_state"] = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            state["best_probs"] = torch.from_numpy(probs)
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch + 1
        print(f"  epoch {epoch + 1}/{SETTINGS['max_epochs']}: loss {loss:.4f}, acc {accuracy:.4f} | val loss "
              f"{val_loss:.4f}, val acc {val_accuracy:.4f}, val macro F1 {val_f1:.4f} | lr {lr:.2e}, {minutes:.1f} min"
              + ("  (best so far)" if state["bad_epochs"] == 0 else f"  ({state['bad_epochs']} without improving)"),
              flush=True)
        CHECKPOINTS_FOLDER.mkdir(parents=True, exist_ok=True)
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), "state": state}, resume)
        backup_files(backup, [resume])

    history = pd.DataFrame(state["history"])
    history["train_minutes"] = history["epoch_minutes"].sum()  # total for the whole run, on every row (as cnnbaseline.py)
    history["chosen"] = history.index == history["val_loss"].idxmin()  # the epoch whose weights were kept
    return state["best_state"], history, state["best_probs"].numpy()


# saving

def save_predictions(val_rows, prob, seed):
    """the same columns as the other models' predictions, for evaluatebaseline.py"""
    predictions = val_rows[["file", "patient", "group", "class", "size"]].copy()
    predictions["pred"] = [CLASSES[k] for k in prob.argmax(axis=1)]
    for k, c in enumerate(CLASSES):
        predictions[f"p_{c}"] = prob[:, k].round(6)
    predictions.to_csv(predictions_path(seed), index=False)


def save_checkpoint(state_dict, seed, history, device):
    """the best weights plus everything needed to use them on another machine without this repo's training code"""
    best = history.loc[history["chosen"]].iloc[0]
    save_atomic({
        "format": CHECKPOINT_FORMAT, "arch": "torchvision resnet50, fc = Sequential(Dropout, Linear(2048, 4))",
        "state_dict": {k: v.contiguous() for k, v in state_dict.items()},
        "classes": CLASSES, "image_size": IMAGE_SIZE, "crop_height": CROP_HEIGHT,
        "input": f"(N, 1, {IMAGE_SIZE}, {IMAGE_SIZE}) grayscale 0-255 from standardize.py; outputs logits",
        "seed": seed, "settings": dict(SETTINGS), "tag": TAG,
        "best_epoch": int(best["epoch"]), "val_loss": float(best["val_loss"]), "val_macro_f1": float(best["val_macro_f1"]),
        "trained_on": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),  # plain str: weights_only loading
    }, checkpoint_path(seed))


def export_best():
    """copies the seed with the highest val macro F1 to checkpoints/resnet50_best.pt (val only, test never used)"""
    scored = []
    for seed in SEEDS:
        if predictions_path(seed).exists() and checkpoint_path(seed).exists():
            predictions = pd.read_csv(predictions_path(seed))
            cm = evaluatebaseline.confusion(predictions["class"].map(CLASSES.index).to_numpy(),
                                            predictions["pred"].map(CLASSES.index).to_numpy())
            scored.append((evaluatebaseline.macro_f1(cm), seed))
    if not scored:
        return None
    f1, seed = max(scored)
    shutil.copy2(checkpoint_path(seed), BEST_CHECKPOINT)
    print(f"best seed {seed} (val macro F1 {f1:.4f}) -> {BEST_CHECKPOINT.relative_to(ROOT).as_posix()}")
    return seed


def remove_other_settings():
    """deletes predictions and histories from other settings, so they're not mixed in with this run's seeds"""
    keep = {predictions_path(seed) for seed in SEEDS} | {history_path(seed) for seed in SEEDS}
    for old in [*RESULTS.glob("predictions_val*.csv"), *RESULTS.glob("history_seed*.csv")]:
        if old not in keep:
            print(f"  removing {old.name} (other settings)")
            old.unlink()


# backup (e.g. to Google Drive, so a Colab disconnect doesn't lose finished epochs)

def backup_target(backup, path):
    """where a file in checkpoints/ or results/resnet50/ goes inside the backup folder"""
    folder = "checkpoints" if path.parent == CHECKPOINTS_FOLDER else f"results/{NAME}"
    return Path(backup) / folder / path.name


def backup_files(backup, paths):
    if not backup:
        return
    for path in paths:
        if path.exists():
            target = backup_target(backup, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def backup_remove(backup, path):
    if backup:
        backup_target(backup, path).unlink(missing_ok=True)


def restore_backup(backup):
    """copies anything in the backup that is missing here (after a disconnect, the Colab disk starts empty)"""
    if not backup:
        return
    for folder, local in [("checkpoints", CHECKPOINTS_FOLDER), (f"results/{NAME}", RESULTS)]:
        for path in sorted((Path(backup) / folder).glob(f"{NAME}*" if folder == "checkpoints" else "*")):
            if path.is_file() and not (local / path.name).exists():
                local.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, local / path.name)
                print(f"  restored {path.name} from {backup}")


def results_files():
    return [p for p in RESULTS.glob("*") if p.is_file()]


def main(backup=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True  # fastest kernels for the fixed input size
    print(f"GPU: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'none found, training on the CPU (very slow)'}"
          f"{f', mixed precision in {amp_dtype(device)}' if device.type == 'cuda' else ''}\n")
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_FOLDER.mkdir(parents=True, exist_ok=True)
    restore_backup(backup)
    remove_other_settings()

    val_rows = evaluatebaseline.read_split("val")
    train_data = val_data = None
    for seed in SEEDS:
        path = predictions_path(seed)
        if path.exists() and checkpoint_path(seed).exists():
            print(f"reusing {path.name}")
            continue
        print(f"no {path.name} yet, fine-tuning seed {seed}", flush=True)
        if train_data is None:  # only decoded when something needs training
            train_data, val_data = arrays("train"), arrays("val")
        best_state, history, prob = train(seed, train_data, val_data, device, backup)
        history.round(6).to_csv(history_path(seed), index=False)
        save_checkpoint(best_state, seed, history, device)
        save_predictions(val_rows, prob, seed)  # after the checkpoint, so a half-finished seed is redone next time
        in_progress_path(seed).unlink(missing_ok=True)
        backup_files(backup, [checkpoint_path(seed), *results_files()])
        backup_remove(backup, in_progress_path(seed))
        best = history.loc[history["chosen"]].iloc[0]
        print(f"seed {seed}: kept epoch {best['epoch']:.0f} of {len(history)}, val macro F1 {best['val_macro_f1']:.4f}, "
              f"{history['train_minutes'].iloc[0]:.0f} min\n", flush=True)

    if export_best() is not None:
        backup_files(backup, [BEST_CHECKPOINT])
    print()
    evaluatebaseline.main()
    backup_files(backup, results_files())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("--backup", help="folder to copy checkpoints and results to after every epoch (e.g. on Drive)")
    main(parser.parse_args().backup)
