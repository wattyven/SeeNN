"""
SeeNN web app: upload OCT B-scans, get each one's predicted class, its referral, and a warning when the model is unsure

    python app/app.py     (from the repository root, then open http://127.0.0.1:7860)

predicts with predict.py, the same code the test-set evaluation used, and the model, uncertainty threshold and urgent rule fixed in configs/final.yaml. uses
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

ROOT = Path(__file__).resolve().parents[1]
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
REFERRAL_COLOURS = {"urgent": "#c62828", "routine": "#1565c0", "observation": "#2e7d32"}  # red, blue, green
DROP_HEIGHT = 130  # pixels: the drop box fits its icon and text with a little padding
COLOUR_LIMIT = 5  # mean distance of a pixel's colour channels from their average, 0-255 (0 in every training scan)

checkpoint = ROOT / FINAL["checkpoint"]
if not checkpoint.exists():  # e.g. on a host: downloaded once, then cached
    checkpoint = hf_hub_download(MODEL_REPO, checkpoint.name)
MODEL, INFO = load_model(checkpoint, "cpu")

LIMITS = f"""
## Limits: Read Before Using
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
            if image.mode in ("I", "F") or image.mode.startswith("I;"):  # converting to 8-bit grayscale would clip them
                return (f"This image has 16- or 32-bit pixels (mode {image.mode}). The model was trained on 8-bit scans: "
                        "save it as an ordinary 8-bit JPEG or PNG.")
            if not (WIDTHS[0] <= width <= WIDTHS[1] and HEIGHTS[0] <= height <= HEIGHTS[1]):
                return (f"This image is {width}x{height} pixels. The model was only trained on scans {WIDTHS[0]}-"
                        f"{WIDTHS[1]} pixels wide and {HEIGHTS[0]}-{HEIGHTS[1]} tall.")
            rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return "This file could not be read as an image. Upload an OCT B-scan as a JPEG or PNG."
    if np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean() > COLOUR_LIMIT:
        return "This image is in colour. OCT B-scans are grayscale, so it is probably not one."
    return None


def classify(paths, only_uncertain, scans):
    """adds the uploaded files to the scans already there. returns all the scans in upload order, the summary, the
    collapsed list of uploaded files, the results (see show), the pop-up closed, the drop area emptied for the next
    upload, and the clear button shown. each scan is a dict: its path, its row in the results table, whether it is uncertain, and (if classified)
    the scan as the model sees it with a caption"""
    if len(paths) > MAX_FILES:
        note = f"**Not added.** {len(paths)} files were uploaded at once; the limit is {MAX_FILES} at a time."
        return (scans, note + "\n\n" + summarize(scans), gr.skip(), gr.skip(), *show(scans, only_uncertain),
                gr.Column(visible=False), None, gr.skip())
    problems = {path: check(path) for path in paths}
    good = [path for path in paths if problems[path] is None]
    predictions, seconds = {}, 0.0
    if good:
        started = time.perf_counter()
        table = predict.predict(good, MODEL)  # standardizes the scans, then predicts, in batches
        seconds = time.perf_counter() - started
        predictions = dict(zip(good, table.to_dict("records")))

    scans = list(scans)
    for path in paths:
        name = Path(path).name
        if problems[path]:
            scans.append({"path": path, "uncertain": False, "seen": None,
                          "row": {"File": name, "Result": f"NOT CLASSIFIED: {problems[path]}"}})
            continue
        row = predictions[path]
        top = max(row[f"p_{c}"] for c in CLASSES)
        flag = top < THRESHOLD
        scans.append({"path": path, "uncertain": flag, "seen": predict.load_scan(path),
                      "caption": f"{name}: {row['pred']}" + (" (uncertain)" if flag else ""),
                      "row": {"File": name, "Result": f"{row['pred']}: {row['referral']} referral"
                              + (" | UNCERTAIN: have a person review this scan" if flag else ""),
                              **{f"P({c})": round(row[f"p_{c}"], 3) for c in CLASSES}}})
        print(f"{name}: {row['pred']} {top:.3f}", flush=True)  # host logs

    timing = ""
    if good:
        timing = (f"Standardizing and classifying the {len(good)} scans just added took {seconds:.2f} s on this "
                  f"host's CPU, {seconds / len(good):.2f} s per scan.")
        print(f"{len(good)} scans in {seconds:.3f} s, {seconds / len(good):.3f} s per scan", flush=True)  # for timing
    files = gr.Accordion(label=f"{len(scans)} Files Uploaded", open=False, visible=True)
    return (scans, summarize(scans, timing), files, [scan["path"] for scan in scans], *show(scans, only_uncertain),
            gr.Column(visible=False), None, gr.Button(visible=True))


def summarize(scans, timing=""):
    """how many scans are classified, uncertain and not classified, what uncertain means, and the last upload's time"""
    if not scans:
        return ""
    classified = sum(scan["seen"] is not None for scan in scans)
    uncertain = sum(scan["uncertain"] for scan in scans)
    lines = [f"**{classified} classified, {uncertain} of them uncertain, {len(scans) - classified} not classified.**"]
    if uncertain:
        lines.append(f"Uncertain means the top probability is below {THRESHOLD}: have a person review those scans "
                     "before acting on the result.")
    return "\n\n".join(lines + ([timing] if timing else []))


def referral_colour(result):
    """the text colour of a result in the table: red for urgent, blue for routine, green for observation"""
    for referral, colour in REFERRAL_COLOURS.items():
        if f"{referral} referral" in result:
            return f"color: {colour}; font-weight: 600"
    return ""


def show(scans, only_uncertain):
    """the results table and gallery for all the scans or only the uncertain ones, and which scans the table shows"""
    shown = [scan for scan in scans if scan["uncertain"] or not only_uncertain]
    table = None
    if shown:  # probabilities to 3 decimals, blank for files that were not classified
        probabilities = [f"P({c})" for c in CLASSES]
        table = (pd.DataFrame([scan["row"] for scan in shown], columns=["File", "Result", *probabilities]).style
                 .map(referral_colour, subset=["Result"]).format("{:.3f}", subset=probabilities, na_rep=""))
    gallery = [(scan["seen"], scan["caption"]) for scan in shown if scan["seen"] is not None]
    return table, gallery, shown


def open_scan(shown, event: gr.SelectData):
    """the clicked row's scan as uploaded and its result, in the pop-up"""
    scan = shown[event.index[0]]
    image = scan["path"] if scan["seen"] is not None else None  # a file that was not classified may not be an image
    return image, f"**{scan['row']['File']}:** {scan['row']['Result']}", gr.Column(visible=True)


# the pop-up: fixed in the middle of the window, with everything behind it dimmed. and the gallery keeps 6 columns even
# with fewer scans, so one scan is not stretched across the page. the drop area never lists the files it receives (they
# are listed under "Files Uploaded" instead), so it shows only a spinner while they upload and are classified. and a
# pointer hand over the results table's rows, which open their scan when clicked
CSS = """
#scan-drop table {display: none !important;}
#results-table .virtual-row, #results-table .virtual-row * {cursor: pointer !important;}
#scans-gallery .grid-container {grid-template-columns: repeat(6, minmax(0, 1fr)) !important;}
#scan-popup {position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%); width: min(92vw, 1100px);
             max-height: 92vh; overflow: auto; z-index: 1000; padding: 16px; border-radius: 12px;
             background: var(--background-fill-primary); box-shadow: 0 0 0 100vmax rgba(0, 0, 0, 0.6);}
"""

with gr.Blocks(title="SeeNN: OCT Triage") as demo:
    gr.Markdown("# SeeNN: OCT Scan Triage\nUpload one or more retinal OCT B-scans (up to "
                f"{MAX_FILES} at a time, added to any already there). The model sorts each into CNV or DME "
                "(urgent referral), drusen (routine) or normal (observation). **Research use only, not for diagnosis.**")
    scans, shown = gr.State([]), gr.State([])

    gr.Markdown("## Upload Scans\nDrag JPEG or PNG scans into the box, or click it to choose them.")
    upload = gr.File(label="OCT B-scans (JPEG or PNG)", show_label=False, file_count="multiple",
                     elem_id="scan-drop", height=DROP_HEIGHT)
    with gr.Accordion("Files Uploaded", open=False, visible=False) as files_box:
        uploaded = gr.File(show_label=False, interactive=False)
    clear = gr.Button("Clear All Scans", size="sm", visible=False)

    gr.Markdown("## Results")
    summary = gr.Markdown()
    gr.Markdown("In upload order. Click a row to open that scan.")
    only_uncertain = gr.Checkbox(label="Show only uncertain scans")
    results = gr.Dataframe(headers=["File", "Result", *(f"P({c})" for c in CLASSES)], show_label=False, wrap=True,
                           interactive=False, elem_id="results-table",
                           column_widths=["18%", "46%", "9%", "9%", "9%", "9%"])

    gr.Markdown("## Scans as the Model Sees Them\nStandardized to 248x248 pixels.")
    seen = gr.Gallery(show_label=False, columns=6, height="auto", elem_id="scans-gallery")
    gr.Markdown(LIMITS)

    with gr.Column(visible=False, elem_id="scan-popup") as popup:
        opened_result = gr.Markdown()
        opened = gr.Image(show_label=False, interactive=False, height="70vh")
        close = gr.Button("Close")

    upload.upload(classify, [upload, only_uncertain, scans],
                  [scans, summary, files_box, uploaded, results, seen, shown, popup, upload, clear])
    clear.click(lambda: ([], "", gr.Accordion(visible=False), None, None, [], [], gr.Column(visible=False),
                         gr.Button(visible=False)), None,
                [scans, summary, files_box, uploaded, results, seen, shown, popup, clear])
    only_uncertain.change(show, [scans, only_uncertain], [results, seen, shown])
    results.select(open_scan, shown, [opened, opened_result, popup])
    close.click(lambda: gr.Column(visible=False), None, popup)

if __name__ == "__main__":
    demo.launch(max_file_size="10mb", css=CSS)
