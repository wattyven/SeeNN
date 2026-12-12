"""
SeeNN web app: upload OCT B-scans, get each one's predicted class, its referral, and a warning when the model is unsure

    python app.py     (from the repository root, then open http://127.0.0.1:7860)

also the entry point of the Hugging Face Space (space/README.md). predicts with predict.py, the same code the test-set
evaluation used, and the model, uncertainty threshold and urgent rule fixed in configs/final.yaml. uses
checkpoints/resnet50_best.pt if it is there, otherwise downloads it from the Hugging Face model repo MODEL_REPO.
"""
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src" / "SeeNN"), str(ROOT / "src" / "SeeNN" / "models")]
import predict  # noqa: E402
from config import CLASSES, load_yaml  # noqa: E402
from resnet50 import load_model  # noqa: E402

FINAL = load_yaml("configs/final.yaml")
MODEL_REPO = "maanajava/seenn-resnet50"  # where the weights live on Hugging Face (too large for GitHub)
THRESHOLD = FINAL["uncertainty_threshold"]
# only scans like the training data are classified: every training scan is between these sizes, and pure gray
WIDTHS, HEIGHTS = (384, 1536), (277, 512)
MAX_FILES = 50  # per upload, so one visitor cannot tie up the host for long
COLOUR_LIMIT = 5  # mean distance of a pixel's colour channels from their average, 0-255 (0 in every training scan)

checkpoint = ROOT / FINAL["checkpoint"]
if not checkpoint.exists():  # on the Space: downloaded once, then cached
    checkpoint = hf_hub_download(MODEL_REPO, checkpoint.name)
MODEL, INFO = load_model(checkpoint, "cpu")

LIMITS = f"""
### Limits: read before using
- **Not a medical device.** Not examined by medical professionals. For research and teaching only, never for diagnosis.
- **One B-scan, four classes.** It looks at a single cross-section, not a full OCT volume, and always answers CNV, DME,
  drusen or normal. A scan with any other condition (a macular hole, a detachment, ...) is still put in one of these four.
- **One dataset.** Trained and tested only on the public Kermany et al. (2018) OCT scans. Scans from other machines or
  clinics may look different and were not tested.
- **Test results** on 1,000 held-out scans (250 per class): urgent scans (CNV or DME) found 99.8% of the time, other
  scans correctly not called urgent 97.8%, macro F1 0.979. These test scans were curated and balanced, so real use will
  likely be worse.
- **The uncertainty warning** appears when the top probability is below {THRESHOLD}. On the test set it flagged 5.7% of
  scans and caught 62% of the mistakes, so a result without a warning can still be wrong (0.8% of them were).
- **Accepted input:** a grayscale JPEG or PNG, {WIDTHS[0]}-{WIDTHS[1]} pixels wide and {HEIGHTS[0]}-{HEIGHTS[1]} tall,
  as in the training data. The app cannot tell whether a grayscale image of that size really is an OCT scan.
- **Speed** is measured on this host for each upload. The first scan after the app wakes up is slower.
"""


def check(path):
    """None if the file looks like the scans the model was trained on, otherwise why it does not"""
    try:
        with Image.open(path) as image:
            width, height = image.size
            if not (WIDTHS[0] <= width <= WIDTHS[1] and HEIGHTS[0] <= height <= HEIGHTS[1]):
                return (f"This image is {width}x{height} pixels. The model was only trained on scans {WIDTHS[0]}-"
                        f"{WIDTHS[1]} pixels wide and {HEIGHTS[0]}-{HEIGHTS[1]} tall.")
            rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return "This file could not be read as an image. Upload an OCT B-scan as a JPEG or PNG."
    if np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean() > COLOUR_LIMIT:
        return "This image is in colour. OCT B-scans are grayscale, so it is probably not one."
    return None


def classify(paths):
    """one row per uploaded file in upload order, the classified scans as the model sees them, and a summary"""
    if not paths:
        return None, None, ""
    if len(paths) > MAX_FILES:
        return None, None, f"**Not classified.** {len(paths)} files were uploaded; the limit is {MAX_FILES} at a time."
    problems = {path: check(path) for path in paths}
    good = [path for path in paths if problems[path] is None]
    predictions, seconds = {}, 0.0
    if good:
        started = time.perf_counter()
        table = predict.predict(good, MODEL)  # standardizes the scans, then predicts, in batches
        seconds = time.perf_counter() - started
        predictions = dict(zip(good, table.to_dict("records")))

    rows, gallery, uncertain = [], [], 0
    for path in paths:
        name = Path(path).name
        if problems[path]:
            rows.append({"file": name, "result": f"NOT CLASSIFIED: {problems[path]}"})
            continue
        row = predictions[path]
        top = max(row[f"p_{c}"] for c in CLASSES)
        flag = top < THRESHOLD
        uncertain += flag
        rows.append({"file": name, "result": f"{row['pred']}: {row['referral']} referral"
                     + (" | UNCERTAIN: have a person review this scan" if flag else ""),
                     **{f"P({c})": round(row[f"p_{c}"], 3) for c in CLASSES}})
        gallery.append((predict.load_scan(path), f"{name}: {row['pred']}" + (" (uncertain)" if flag else "")))
        print(f"{name}: {row['pred']} {top:.3f}", flush=True)  # host logs

    summary = [f"**{len(good)} classified, {uncertain} of them uncertain, {len(paths) - len(good)} not classified.**"]
    if uncertain:
        summary.append(f"Uncertain means the top probability is below {THRESHOLD}: have a person review those scans "
                       "before acting on the result.")
    if good:
        summary.append(f"Standardizing and classifying took {seconds:.2f} s on this host's CPU, "
                       f"{seconds / len(good):.2f} s per scan.")
        print(f"{len(good)} scans in {seconds:.3f} s, {seconds / len(good):.3f} s per scan", flush=True)  # for timing
    return pd.DataFrame(rows), gallery, "\n\n".join(summary)


with gr.Blocks(title="SeeNN: OCT triage") as demo:
    gr.Markdown("# SeeNN: OCT scan triage\nUpload one or more retinal OCT B-scans (up to "
                f"{MAX_FILES} at a time). The model sorts each into CNV or DME (urgent referral), drusen (routine) or "
                "normal (observation). **Research use only, not for diagnosis.**")
    upload = gr.File(label="OCT B-scans (JPEG or PNG)", file_count="multiple")
    summary = gr.Markdown()
    results = gr.Dataframe(label="results, in upload order", wrap=True)
    seen = gr.Gallery(label="the scans as the model sees them (standardized to 248x248)", columns=6, height="auto")
    gr.Markdown(LIMITS)
    upload.upload(classify, upload, [results, seen, summary])
    upload.clear(lambda: (None, None, ""), None, [results, seen, summary])

if __name__ == "__main__":
    demo.launch(max_file_size="10mb")
