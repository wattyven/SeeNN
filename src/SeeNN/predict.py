"""
classifies OCT scans with a fine-tuned ResNet-50 saved by models/resnet50.py, no training needed

    python src/SeeNN/predict.py path/to/scan.jpeg [more scans or folders] [--out predictions.csv]
    python src/SeeNN/predict.py data/OCT/test/DME --checkpoint checkpoints/resnet50_seed7615.pt

raw scans (jpeg or png, any size) are standardized exactly as standardize.py does (grayscale, white corner wedges filled,
top 496 rows kept, resized to 248x248), so results match the validation scores. pass --standardized for PNGs already
written by standardize.py. runs on the GPU if there is one, otherwise on the CPU (a few scans per second).

prints each scan's predicted class, the referral it implies (CNV or DME: urgent, DRUSEN: routine, NORMAL: observation)
and the probability of each class. NOT EXAMINED BY MEDICAL PROFESSIONALS: for research use only, not for diagnosis.

needs torch and torchvision plus this repo's requirements; the checkpoint comes from notebooks/03_resnet50.ipynb
(checkpoints/resnet50_best.pt by default)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # src/SeeNN
sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))
import standardize  # noqa: E402
from config import CLASSES, CROP_HEIGHT, IMAGE_SIZE  # noqa: E402
from resnet50 import BEST_CHECKPOINT, load_model  # noqa: E402

REFERRAL = {"CNV": "urgent", "DME": "urgent", "DRUSEN": "routine", "NORMAL": "observation"}
EXTENSIONS = (".jpeg", ".jpg", ".png")


def find_scans(paths):
    """files as given, and every jpeg or png inside the folders given, sorted"""
    found = []
    for path in map(Path, paths):
        if path.is_dir():
            found += sorted(p for p in path.rglob("*") if p.suffix.lower() in EXTENSIONS)
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(path)
    return found


def load_scan(path, standardized=False):
    """one scan as a (248, 248) uint8 array, standardized by standardize.py's own function unless it already was"""
    if standardized:
        with Image.open(path) as image:
            gray = image.convert("L")
        if gray.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"{path} is {gray.size[0]}x{gray.size[1]}, not a standardized {IMAGE_SIZE}x{IMAGE_SIZE} scan")
    else:
        _, gray, _ = standardize.standardize(path)
    return np.asarray(gray, dtype=np.uint8)


@torch.no_grad()
def predict(paths, model, device="cpu", standardized=False, batch_size=32):
    """one row per scan: path, predicted class, referral and the probability of each class"""
    rows = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        x = torch.from_numpy(np.stack([load_scan(p, standardized) for p in chunk])).unsqueeze(1).to(device)
        prob = torch.softmax(model(x).float(), dim=1).cpu().numpy()
        for path, p in zip(chunk, prob):
            pred = CLASSES[int(p.argmax())]
            rows.append({"path": str(path), "pred": pred, "referral": REFERRAL[pred],
                         **{f"p_{c}": round(float(v), 6) for c, v in zip(CLASSES, p)}})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="classify OCT scans with a saved fine-tuned ResNet-50")
    parser.add_argument("paths", nargs="+", help="scans (jpeg or png) and/or folders of scans")
    parser.add_argument("--checkpoint", default=str(BEST_CHECKPOINT), help="a .pt file saved by models/resnet50.py")
    parser.add_argument("--standardized", action="store_true", help="the scans are already 248x248 PNGs from standardize.py")
    parser.add_argument("--out", help="also write the table to this csv file")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, info = load_model(args.checkpoint, args.device)
    if (info["image_size"], info["crop_height"]) != (IMAGE_SIZE, CROP_HEIGHT):
        sys.exit(f"the checkpoint was trained on {info['image_size']}px scans cropped to {info['crop_height']} rows, "
                 f"but config.yaml says {IMAGE_SIZE} and {CROP_HEIGHT}: set image_size and crop_height to match")
    if list(info["classes"]) != list(CLASSES):
        sys.exit(f"the checkpoint's classes {info['classes']} differ from config.yaml's {CLASSES}")
    print(f"{Path(args.checkpoint).name}: seed {info['seed']}, val macro F1 {info['val_macro_f1']:.4f}, on {args.device}")

    scans = find_scans(args.paths)
    table = predict(scans, model, args.device, args.standardized)
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 60):
        print(table.to_string(index=False))
    print("\n" + ", ".join(f"{n} {c}" for c, n in table["pred"].value_counts().items()) + f" ({len(table)} scans)")
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
