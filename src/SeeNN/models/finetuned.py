"""
fine-tuned pretrained model: an ImageNet-pretrained backbone from keras.applications (MobileNetV3Large or
InceptionV3, set in configs/finetuned.yaml) with a new head for the 4 classes

Trained in two stages in one run:
1. the backbone is frozen and only the new head is trained (global average pooling, dropout, softmax)
2. the backbone's layers after unfreeze_after are unfrozen and training continues at a much lower learning rate.
   unfreeze_after: null skips stage 2, which gives the frozen-backbone model (one of the values tried when tuning)
Each stage stops early on val loss and keeps its best epoch, so the run ends with the best epoch of its last stage.
Whether stage 2 helps shows when it is compared with the frozen run (unfreeze_after: null).

The model takes the same 248x248 grayscale scans as the M4 CNN, as raw 0-255 pixels: it copies the one channel into
the three that ImageNet models expect and scales the pixels the way its ImageNet weights were trained, so a saved
model can be given a scan directly. Trained with the same class-weighted cross-entropy and early stopping as the M4
CNN (add_weights is imported from cnnbaseline.py, so both are weighted the same way). hflip: true adds random
left-right flips of the training scans, against overfitting (as in the ResNet-50).

Per-epoch history and val predictions are saved to results/<backbone>/, and the trained models to checkpoints. 
Predictions from other settings are kept, so tuning runs can be compared.
"""
import os

# both have to be set before keras and torch are imported (same as cnnbaseline.py)
os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import gc
import sys
import time
from pathlib import Path

import keras
import pandas as pd
import torch
from keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/SeeNN, for the modules below
import cnnbaseline  # add_weights, so the class weights match the M4 CNN
import evaluatebaseline
import pipeline
from config import CHECKPOINTS_FOLDER, run_config
from split import CLASSES

RUN = run_config("finetuned")  # configs/finetuned.yaml
BACKBONE = RUN["backbone"]
SEEDS = RUN["seeds"]
RESULTS = evaluatebaseline.RESULTS_FOLDER / BACKBONE
SETTINGS = {name: RUN[name] for name in ("dropout", "learning_rate", "unfreeze_after", "finetune_learning_rate",
                                          "max_epochs", "patience", "hflip")}
SETTINGS["batch_size"] = pipeline.BATCH_SIZE  # from config.yaml

# every setting above goes into the predictions file's name
# fine-tuning learning rate only matters when unfrozen, so frozen runs don't get a separate file
UNFROZEN = (f"after-{SETTINGS['unfreeze_after']}_ft{SETTINGS['finetune_learning_rate']:g}"
            if SETTINGS["unfreeze_after"] else "frozen")
TAG = (f"in{pipeline.INPUT_SHAPE[0]}_{UNFROZEN}_drop{SETTINGS['dropout']:g}_adam{SETTINGS['learning_rate']:g}"
       f"_batch{SETTINGS['batch_size']}_ep{SETTINGS['max_epochs']}_pat{SETTINGS['patience']}"
       f"{'_hflip' if SETTINGS['hflip'] else ''}")  # runs without flips keep their old file names


def predictions_path(seed):
    return RESULTS / f"predictions_val_seed{seed}_{TAG}.csv"


def history_path(seed):
    return RESULTS / f"history_seed{seed}_{TAG}.csv"


def build_model(dropout):
    """raw grayscale scan -> 3 channels -> ImageNet scaling -> frozen backbone -> dropout -> softmax.
    returns the model and its backbone, which stage 2 unfreezes"""
    inputs = keras.Input(shape=pipeline.INPUT_SHAPE)  # 248 x 248 x 1, pixels 0-255
    x = inputs
    if SETTINGS["hflip"]:
        # flips half the training scans left-right, a different half each epoch, so the model can't memorise them as
        # easily. a realistic change: a left eye's scan looks like a mirrored right eye's. keras only flips while
        # training, so validation, test and the saved model see the scans as they are
        x = layers.RandomFlip("horizontal")(x)
    x = layers.Concatenate()([x, x, x])  # the grayscale scan in all 3 channels the ImageNet weights expect
    shape = (*pipeline.INPUT_SHAPE[:2], 3)
    if BACKBONE == "mobilenetv3large":
        # scales the 0-255 pixels itself (include_preprocessing=True by default)
        # include_top=False drops the 1000-class ImageNet classifier; pooling="avg" ends in global average pooling, as in M4
        base = keras.applications.MobileNetV3Large(input_shape=shape, include_top=False, weights="imagenet", pooling="avg")
    elif BACKBONE == "inceptionv3":
        base = keras.applications.InceptionV3(input_shape=shape, include_top=False, weights="imagenet", pooling="avg")
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # InceptionV3's ImageNet weights expect pixels from -1 to 1
    else:
        raise ValueError(f"unknown backbone {BACKBONE!r} in configs/finetuned.yaml")
    
    base.trainable = False  # stage 1: only the new head learns (stage 2 unfreezes the top of the backbone)

    # training=False keeps the backbone's batch normalization on its ImageNet statistics, also once stage 2 unfreezes
    # layers (otherwise they would be re-estimated from our batches and the pretrained features would shift)
    x = base(x, training=False)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)  # probabilities of CNV, DME, DRUSEN, NORMAL
    model = keras.Model(inputs, outputs)
    compile_model(model, SETTINGS["learning_rate"])
    return model, base


def compile_model(model, learning_rate):
    """the same loss and optimizer in both stages, only the learning rate changes. keras only applies changes to
    which layers are trainable when the model is compiled again, so stage 2 calls this after unfreezing"""
    model.compile(loss="sparse_categorical_crossentropy",
                  optimizer=keras.optimizers.Adam(learning_rate=learning_rate), metrics=["accuracy"])


def unfreeze(base, after):
    """makes every backbone layer after the one named `after` trainable, and leaves the rest frozen"""
    names = [layer.name for layer in base.layers]

    # if layer doesn't exist
    if after not in names:
        raise ValueError(f"no layer named {after!r} in {BACKBONE}: set unfreeze_after in configs/finetuned.yaml")
    
    start = names.index(after) + 1
    base.trainable = True  # turn the whole backbone on first: while it is off, none of its layers can train
    for layer in base.layers[:start]:  # then turn the layers up to and including `after` back off
        layer.trainable = False


class FreeMemory(keras.callbacks.Callback):
    """each training step leaves objects on the GPU (about 30 MB each step with MobileNetV3Large) that python only frees
    when its garbage collector runs, which is not often enough: stage 2 ran out of the T4's memory. collecting every
    50 steps keeps the leftovers under about 1.5 GB. it only frees unused memory, so the results don't change"""
    def on_train_batch_end(self, batch, logs=None):
        if batch % 50 == 0:
            gc.collect()


def fit_stage(model, train_ds, val_ds, stage, first_epoch):
    """one stage of training with early stopping. returns one row per epoch, with the stage's total minutes"""
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=SETTINGS["patience"], restore_best_weights=True)
    started = time.perf_counter()
    fit = model.fit(train_ds, validation_data=val_ds, initial_epoch=first_epoch,
                    epochs=first_epoch + SETTINGS["max_epochs"], callbacks=[stop, FreeMemory()], verbose=2,
                    shuffle=False)  # tf.data already shuffles train
    epochs = pd.DataFrame(fit.history)
    epochs.insert(0, "epoch", range(first_epoch + 1, first_epoch + len(epochs) + 1))
    epochs.insert(1, "stage", stage)
    # total for the stage, on each of its rows. stage 2 epochs are slower (training passes back through the backbone),
    # so the two stages are timed separately for the compute budget
    epochs["stage_minutes"] = (time.perf_counter() - started) / 60
    return epochs


def train(seed):
    """trains one model on train, keeping the weights from the last stage's epoch with the lowest class-weighted val loss"""
    keras.utils.set_random_seed(seed)  # initial weights of the head, dropout
    _, train_labels = pipeline.read_split("train")
    _, val_labels = pipeline.read_split("val")
    # raw pixels (normalize=False): the model does its own scaling
    train_ds = cnnbaseline.add_weights(
        pipeline.make_dataset("train", SETTINGS["batch_size"], seed=seed, normalize=False), train_labels)
    val_ds = pipeline.make_dataset("val", SETTINGS["batch_size"], normalize=False)  # not shuffled, in splits.csv order
    weighted_val_ds = cnnbaseline.add_weights(val_ds, val_labels)

    model, base = build_model(SETTINGS["dropout"])
    model.summary()  # trainable parameter count with the backbone frozen

    history = fit_stage(model, train_ds, weighted_val_ds, stage=1, first_epoch=0)

    # stage 2 runs
    if SETTINGS["unfreeze_after"]:
        unfreeze(base, SETTINGS["unfreeze_after"])
        compile_model(model, SETTINGS["finetune_learning_rate"])
        model.summary()  # trainable parameter count in stage 2 (the number the report needs, M5 guideline 4.3)
        stage2 = fit_stage(model, train_ds, weighted_val_ds, stage=2, first_epoch=len(history))
        history = pd.concat([history, stage2], ignore_index=True)

    # early stopping restores the best epoch of each stage, so the weights kept are the last stage's best epoch
    last = history["stage"] == history["stage"].max()
    history["chosen"] = history.index == history.loc[last, "val_loss"].idxmin()  # the epoch whose weights were kept
    prob = model.predict(val_ds, verbose=0)
    return model, history, prob


def save_predictions(val_rows, prob, seed):
    """the trained model's val probabilities, in the same format as the M4 models' predictions files"""
    predictions = val_rows[["file", "patient", "group", "class", "size"]].copy()
    predictions["pred"] = [CLASSES[k] for k in prob.argmax(axis=1)]
    for k, c in enumerate(CLASSES):
        predictions[f"p_{c}"] = prob[:, k].round(6)
    predictions.to_csv(predictions_path(seed), index=False)


def main():
    torch.use_deterministic_algorithms(True)  # same seed, same run (as in cnnbaseline.py)
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"backbone: {BACKBONE}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none found, training on the CPU'}\n")

    val_rows = evaluatebaseline.read_split("val")
    for seed in SEEDS:
        path = predictions_path(seed)
        if path.exists():
            print(f"reusing {path.name}")
            continue
        print(f"no {path.name} yet, training seed {seed}", flush=True)
        model, history, prob = train(seed)
        history.round(4).to_csv(history_path(seed), index=False)
        CHECKPOINTS_FOLDER.mkdir(exist_ok=True)
        model.save(CHECKPOINTS_FOLDER / f"{BACKBONE}_seed{seed}_{TAG}.keras")  # for M6, and the CPU timing and file size
        save_predictions(val_rows, prob, seed)  # last, so a half-finished run is retrained next time


if __name__ == "__main__":
    main()
