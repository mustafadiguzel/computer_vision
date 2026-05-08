import os
import glob
import cv2
import numpy as np

# ── Dizin yolları ──────────────────────────────────────────────────────────────
BASE_DIR        = r"C:\Users\mustafa\Desktop\computer_vision\CEDAR_split\train"
GENUINE_IN_DIR  = os.path.join(BASE_DIR, "genuine")
FORGED_IN_DIR   = os.path.join(BASE_DIR, "forged")

OUTPUT_BASE     = r"C:\Users\mustafa\Desktop\computer_vision\CEDAR_split\train_preprocessed"
GENUINE_OUT_DIR = os.path.join(OUTPUT_BASE, "genuine")
FORGED_OUT_DIR  = os.path.join(OUTPUT_BASE, "forged")

os.makedirs(GENUINE_OUT_DIR, exist_ok=True)
os.makedirs(FORGED_OUT_DIR,  exist_ok=True)


def preprocess(img_bgr):
    """Grayscale dönüşümü → OTSU binarization."""
    gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bin_img


def process_folder(in_dir, out_dir, label):
    files = sorted(glob.glob(os.path.join(in_dir, "*.png")))
    if not files:
        files = sorted(glob.glob(os.path.join(in_dir, "*.jpg")))

    success, fail = 0, 0
    for fpath in files:
        img = cv2.imread(fpath)
        if img is None:
            print(f"  [HATA] Okunamadı: {fpath}")
            fail += 1
            continue

        processed = preprocess(img)
        out_path  = os.path.join(out_dir, os.path.basename(fpath))
        cv2.imwrite(out_path, processed)
        success += 1

        if success % 100 == 0:
            print(f"  {label}: {success}/{len(files)} işlendi")

    print(f"{label} tamamlandı — Başarılı: {success}, Hata: {fail}")
    return success, fail


# ── Ana işlem ─────────────────────────────────────────────────────────────────
print("=== CEDAR train ön işleme başladı ===\n")

process_folder(GENUINE_IN_DIR, GENUINE_OUT_DIR, "Genuine")
process_folder(FORGED_IN_DIR,  FORGED_OUT_DIR,  "Forged")

print(f"\nÖn işlenmiş görseller kaydedildi → {OUTPUT_BASE}")
