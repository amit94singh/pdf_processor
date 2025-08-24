"""
PDF Figure, Caption, and Algorithm Extractor
--------------------------------------------
This script extracts figures, their captions, and algorithms from scientific PDFs
using LayoutParser + Detectron2 for layout detection and PyMuPDF for text parsing.

Author: Amit Kumar
"""

import os
import re
import json
import cv2
import fitz
import layoutparser as lp
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Optional

# ==============================
# CONFIGURATION
# ==============================
PDF_PATH = "/mnt/prj002/Amit/demo/pdf/AdaptiveKeyframeSamplingforLongVideoUnderstanding.pdf"
OUT_DIR = "/mnt/prj002/Amit/demo/pdf_out/"
CONF_THRESH = 0.50
DPI = 300
DEVICE = "cuda"
MAX_GAP_PX = 160  # for captions
SAME_COLUMN_X_OVERLAP = 0.25

CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.)(\s*\d+|[A-Za-z]\d*)\s*[:\-\.]\s*", re.IGNORECASE)
ALGO_RE = re.compile(r"^\s*Algorithm\s+\d+", re.IGNORECASE)

# Output folders
IMAGES_DIR = os.path.join(OUT_DIR, "images")
CAPTIONS_DIR = os.path.join(OUT_DIR, "captions")
ALGO_DIR = os.path.join(OUT_DIR, "algorithms")
for d in [IMAGES_DIR, CAPTIONS_DIR, ALGO_DIR]:
    os.makedirs(d, exist_ok=True)


# ==============================
# UTILS
# ==============================
def box_iou_xoverlap_ratio(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    """Compute horizontal overlap ratio between two boxes."""
    ax1, _, ax2, _ = a
    bx1, _, bx2, _ = b
    inter = max(0, min(ax2, bx2) - max(ax1, bx1))
    a_w = max(1, ax2 - ax1)
    b_w = max(1, bx2 - bx1)
    return inter / max(1, min(a_w, b_w))

def near_vertically(fig_box, text_box, max_gap=MAX_GAP_PX):
    """Check if text is vertically near a figure."""
    _, fy1, _, fy2 = fig_box
    _, ty1, _, ty2 = text_box
    if ty1 >= fy2 and (ty1 - fy2) <= max_gap:
        return True, ty1 - fy2, "below"
    if fy1 >= ty2 and (fy1 - ty2) <= max_gap:
        return True, fy1 - ty2, "above"
    return False, float("inf"), None

def choose_best_caption(fig_box, text_blocks):
    """Find the most likely caption for a figure."""
    candidates = []
    for tb in text_blocks:
        if not CAPTION_RE.search(tb["text"]):
            continue
        x_overlap = box_iou_xoverlap_ratio(fig_box, tb["bbox"])
        near, gap, pos = near_vertically(fig_box, tb["bbox"])
        if x_overlap >= SAME_COLUMN_X_OVERLAP and near:
            candidates.append((gap, pos, tb["text"], tb["bbox"]))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[1] != "below", x[0]))  # prefer below
    return {"caption": candidates[0][2].strip(), "bbox": candidates[0][3]}


# ==============================
# DETECTION
# ==============================
def load_layout_model():
    """Load LayoutParser Detectron2 model."""
    try:
        model = lp.Detectron2LayoutModel(
            config_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
            model_path='/mnt/prj002/Amit/demo/pdf/model_final.pth',
            label_map={0: "text", 1: "title", 2: "list", 3: "table", 4: "figure"},
            extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", CONF_THRESH],
            device=DEVICE,
        )
        return model
    except Exception as e:
        raise RuntimeError(f"Error loading layout model: {e}")


# ==============================
# EXTRACTION
# ==============================
def extract_text_blocks(page, pix):
    """Extract text blocks with pixel coordinates."""
    sx = pix.width / page.rect.width
    sy = pix.height / page.rect.height
    blocks = []
    for (x0, y0, x1, y1, text, *_rest) in page.get_text("blocks"):
        if text.strip():
            blocks.append({
                "bbox": (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)),
                "text": text.replace("\n", " ").strip(),
            })
    return blocks

def save_crop(image, bbox, out_path):
    """Save cropped region from image."""
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2]
    cv2.imwrite(out_path, crop)
    return os.path.abspath(out_path)

def extract_figures_and_captions(image, figures, text_blocks, page_num, idx_counter, manifest):
    """Extract figures and their captions."""
    for fig in figures:
        fx1, fy1, fx2, fy2 = map(int, fig.coordinates)
        fig_path = save_crop(image, (fx1, fy1, fx2, fy2), os.path.join(IMAGES_DIR, f"figure_{idx_counter:04d}.png"))

        best_caption = choose_best_caption((fx1, fy1, fx2, fy2), text_blocks)
        caption_path = None
        if best_caption:
            caption_path = save_crop(image, best_caption["bbox"], os.path.join(CAPTIONS_DIR, f"caption_{idx_counter:04d}.png"))

        manifest.append({
            "id": idx_counter,
            "type": "figure",
            "page": page_num,
            "bbox": [fx1, fy1, fx2, fy2],
            "image_path": fig_path,
            "caption": best_caption["caption"] if best_caption else None,
            "caption_bbox": best_caption["bbox"] if best_caption else None,
            "caption_image": caption_path
        })
        idx_counter += 1
    return idx_counter

def extract_algorithms(image, text_blocks, page_num, idx_counter, manifest):
    """Extract algorithms with block merging."""
    for tb in text_blocks:
        if ALGO_RE.search(tb["text"]):
            ax1, ay1, ax2, ay2 = tb["bbox"]
            algo_text = [tb["text"]]
            curr_bottom = ay2
            for other in text_blocks:
                ox1, oy1, ox2, oy2 = other["bbox"]
                if oy1 > curr_bottom and oy1 - curr_bottom <= 100:
                    algo_text.append(other["text"])
                    curr_bottom = oy2
                    ax1, ax2, ay2 = min(ax1, ox1), max(ax2, ox2), max(ay2, oy2)

            algo_path = save_crop(image, (ax1, ay1, ax2, ay2), os.path.join(ALGO_DIR, f"algorithm_{idx_counter:04d}.png"))
            manifest.append({
                "id": idx_counter,
                "type": "algorithm",
                "page": page_num,
                "bbox": [ax1, ay1, ax2, ay2],
                "image_path": algo_path,
                "text": " ".join(algo_text)
            })
            idx_counter += 1
    return idx_counter


# ==============================
# MAIN PIPELINE
# ==============================
def extract_from_pdf(pdf_path: str, out_dir: str):
    """Main extraction pipeline."""
    model = load_layout_model()
    doc = fitz.open(pdf_path)
    manifest = []
    idx_counter = 1

    for pno in range(len(doc)):
        page = doc[pno]
        pix = page.get_pixmap(dpi=DPI)
        image = cv2.imdecode(np.frombuffer(pix.tobytes(), np.uint8), cv2.IMREAD_COLOR)

        layout = model.detect(image)
        figures = [b for b in layout if b.type == "figure"]
        text_blocks = extract_text_blocks(page, pix)

        idx_counter = extract_figures_and_captions(image, figures, text_blocks, pno + 1, idx_counter, manifest)
        idx_counter = extract_algorithms(image, text_blocks, pno + 1, idx_counter, manifest)

    with open(os.path.join(out_dir, "extracted_manifest.jsonl"), "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"Done. Saved {len(manifest)} items to {out_dir}")


if __name__ == "__main__":
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    extract_from_pdf(PDF_PATH, OUT_DIR)
