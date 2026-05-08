"""
SigNet-F: Siamese CNN for offline handwritten signature verification.
Train : CEDAR_split/train_preprocessed  (grayscale + OTSU uygulanmış)
Test  : CEDAR_split/test                (on-the-fly preprocessing uygulanır)

Referans:
  Dey, S. et al. "SigNet: Convolutional Siamese Network for Writer Independent
  Offline Signature Verification." arXiv:1707.02131 (2017)
"""

import os
import re
import glob
import random
import itertools
from collections import defaultdict

import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from sklearn.metrics import roc_curve, auc, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ─── Dizin yapısı ─────────────────────────────────────────────────────────────
BASE_DIR     = r"C:\Users\mustafa\Desktop\computer_vision\CEDAR_split"
TRAIN_GEN    = os.path.join(BASE_DIR, "train_preprocessed", "genuine")
TRAIN_FORG   = os.path.join(BASE_DIR, "train_preprocessed", "forged")
TEST_GEN     = os.path.join(BASE_DIR, "test",  "genuine")
TEST_FORG    = os.path.join(BASE_DIR, "test",  "forged")
SAVE_DIR     = os.path.join(BASE_DIR, "signet_f_output")
os.makedirs(SAVE_DIR, exist_ok=True)

# ─── Hiperparametreler ────────────────────────────────────────────────────────
IMG_H           = 155
IMG_W           = 220
BATCH_SIZE      = 32
EPOCHS          = 50
LR              = 1e-4
WEIGHT_DECAY    = 1e-4
MARGIN          = 1.0       # contrastive loss marjı
SCHED_STEP      = 10        # LR yarıya inme adımı (epoch)
SCHED_GAMMA     = 0.5
PAIRS_PER_TRAIN = 20        # yazar başına eğitim çifti
PAIRS_PER_TEST  = 15        # yazar başına test çifti

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan cihaz : {DEVICE}")


# ─── Preprocessing (test seti için on-the-fly) ────────────────────────────────
def preprocess_otsu(gray: np.ndarray) -> np.ndarray:
    """Grayscale görüntüye OTSU binarization uygular."""
    if gray is None:
        return None
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


# ─── Veri yükleme ─────────────────────────────────────────────────────────────
def parse_writer_id(filepath: str) -> int:
    """Dosya adından yazar ID'sini çıkarır.
    Örnek: original_5_12.png → 5,  forgeries_3_7.png → 3
    """
    m = re.search(r"_(\d+)_\d+", os.path.basename(filepath))
    return int(m.group(1)) if m else -1


def load_and_group(genuine_dir: str, forged_dir: str,
                   apply_preprocess: bool = False):
    """
    Tüm imzaları yazar ID'sine göre gruplandırır.
    apply_preprocess=True → test seti için OTSU uygular.
    Döndürür: (gen_by_writer, forg_by_writer)  dict[int, list[ndarray]]
    """
    def read(path: str) -> np.ndarray | None:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        if apply_preprocess:
            img = preprocess_otsu(img)
        return img.astype(np.float32) / 255.0

    gen_by_writer  = defaultdict(list)
    forg_by_writer = defaultdict(list)

    for fpath in sorted(glob.glob(os.path.join(genuine_dir,  "*.png"))):
        wid = parse_writer_id(fpath)
        if wid >= 0:
            img = read(fpath)
            if img is not None:
                gen_by_writer[wid].append(img)

    for fpath in sorted(glob.glob(os.path.join(forged_dir, "*.png"))):
        wid = parse_writer_id(fpath)
        if wid >= 0:
            img = read(fpath)
            if img is not None:
                forg_by_writer[wid].append(img)

    return gen_by_writer, forg_by_writer


# ─── Çift (pair) oluşturma ────────────────────────────────────────────────────
def build_pairs(gen_by_writer: dict, forg_by_writer: dict, n_pairs: int):
    """
    Her yazar için n_pairs pozitif + n_pairs negatif çift oluşturur.
    Pozitif (genuine-genuine) : etiket = 1  (yakın olmalı)
    Negatif (genuine-forged)  : etiket = 0  (uzak olmalı)
    """
    pairs, labels = [], []

    for wid in sorted(gen_by_writer.keys()):
        gen_imgs  = gen_by_writer[wid]
        forg_imgs = forg_by_writer.get(wid, [])

        if len(gen_imgs) < 2:
            continue

        # Pozitif çiftler
        combos = list(itertools.combinations(range(len(gen_imgs)), 2))
        random.shuffle(combos)
        for i, j in combos[:n_pairs]:
            pairs.append((gen_imgs[i], gen_imgs[j]))
            labels.append(1)

        # Negatif çiftler
        if not forg_imgs:
            continue
        g_idx = list(range(len(gen_imgs)))  * 4
        f_idx = list(range(len(forg_imgs))) * 4
        random.shuffle(g_idx)
        random.shuffle(f_idx)
        neg = 0
        for gi, fi in zip(g_idx, f_idx):
            if neg >= n_pairs:
                break
            pairs.append((gen_imgs[gi], forg_imgs[fi]))
            labels.append(0)
            neg += 1

    return pairs, labels


# ─── PyTorch Dataset ──────────────────────────────────────────────────────────
class SignaturePairDataset(Dataset):
    def __init__(self, pairs, labels):
        self.pairs  = pairs
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_a, img_b = self.pairs[idx]
        t_a = torch.from_numpy(img_a).unsqueeze(0)   # (1, H, W)
        t_b = torch.from_numpy(img_b).unsqueeze(0)
        lbl = torch.tensor(self.labels[idx], dtype=torch.float32)
        return t_a, t_b, lbl


# ─── SigNet-F mimarisi ────────────────────────────────────────────────────────
class SigNetF(nn.Module):
    """
    Siamese ağının tek dalı (feature extractor).
    Giriş : (B, 1, 155, 220)
    Çıkış : (B, 128)  — L2 normalleştirilmiş gömme vektörü

    Hesaplanan özellik haritası boyutları (155×220 için):
      Conv1(stride=4)   → 37×53
      MaxPool           → 18×26
      Conv2             → 18×26
      MaxPool           → 8×12
      Conv3/4/5         → 8×12
      MaxPool           → 3×5
      Flatten           → 256 × 3 × 5 = 3840
    """
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # Blok 1
            nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=0),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Blok 2
            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Blok 3
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),

            # Blok 4
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),

            # Blok 5
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(256 * 3 * 5, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(2048, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(2048, 128),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return F.normalize(x, p=2, dim=1)


class SiameseNet(nn.Module):
    """İki dalı paylaşan Siamese sarmalayıcı."""
    def __init__(self):
        super().__init__()
        self.branch = SigNetF()

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor):
        emb_a = self.branch(x_a)
        emb_b = self.branch(x_b)
        dist  = F.pairwise_distance(emb_a, emb_b, p=2)
        return dist, emb_a, emb_b


# ─── Contrastive Loss ─────────────────────────────────────────────────────────
class ContrastiveLoss(nn.Module):
    """
    L = y * d²  +  (1-y) * max(margin - d, 0)²
    y=1 → genuine çift (yaklaştır)
    y=0 → sahte çift   (uzaklaştır)
    """
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, dist: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        pos = label       * dist.pow(2)
        neg = (1 - label) * F.relu(self.margin - dist).pow(2)
        return (pos + neg).mean()


# ─── Değerlendirme ────────────────────────────────────────────────────────────
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module):
    """Loss, Accuracy, AUC ve EER döndürür."""
    model.eval()
    total_loss               = 0.0
    all_dists: list[float]   = []
    all_labels: list[float]  = []

    with torch.no_grad():
        for xa, xb, lbl in loader:
            xa, xb, lbl = xa.to(DEVICE), xb.to(DEVICE), lbl.to(DEVICE)
            dist, _, _  = model(xa, xb)
            total_loss += loss_fn(dist, lbl).item()
            all_dists.extend(dist.cpu().numpy().tolist())
            all_labels.extend(lbl.cpu().numpy().tolist())

    dists  = np.array(all_dists)
    labels = np.array(all_labels)

    # ROC → AUC  (mesafe düştükçe genuine → eksi işaretle)
    fpr, tpr, thresholds = roc_curve(labels, -dists)
    roc_auc = auc(fpr, tpr)

    # EER: FPR ≈ FNR olduğu nokta
    fnr     = 1.0 - tpr
    eer_idx = np.argmin(np.abs(fnr - fpr))
    eer     = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

    # En iyi accuracy eşiği
    accs     = [accuracy_score(labels, (dists < t).astype(int)) for t in thresholds]
    best_acc = float(max(accs))
    best_thr = float(thresholds[int(np.argmax(accs))])

    avg_loss = total_loss / len(loader)
    return avg_loss, best_acc, roc_auc, eer, best_thr


# ─── Eğitim ───────────────────────────────────────────────────────────────────
def train():
    # Veri yükleme
    print("Veri yükleniyor...\n")
    train_gen,  train_forg  = load_and_group(TRAIN_GEN,  TRAIN_FORG,  apply_preprocess=False)
    test_gen,   test_forg   = load_and_group(TEST_GEN,   TEST_FORG,   apply_preprocess=True)

    print(f"  Train → {len(train_gen)} yazar genuine, {len(train_forg)} yazar forged")
    print(f"  Test  → {len(test_gen)} yazar genuine, {len(test_forg)} yazar forged")

    # Çift oluşturma
    train_pairs, train_labels = build_pairs(train_gen, train_forg, PAIRS_PER_TRAIN)
    test_pairs,  test_labels  = build_pairs(test_gen,  test_forg,  PAIRS_PER_TEST)

    pos_tr = sum(train_labels)
    pos_te = sum(test_labels)
    print(f"\n  Train çift : {len(train_labels):,}  (pos={pos_tr}, neg={len(train_labels)-pos_tr})")
    print(f"  Test  çift : {len(test_labels):,}   (pos={pos_te}, neg={len(test_labels)-pos_te})\n")

    # DataLoader
    train_ds     = SignaturePairDataset(train_pairs, train_labels)
    test_ds      = SignaturePairDataset(test_pairs,  test_labels)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # Model
    model   = SiameseNet().to(DEVICE)
    loss_fn = ContrastiveLoss(margin=MARGIN)
    optim   = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched   = StepLR(optim, step_size=SCHED_STEP, gamma=SCHED_GAMMA)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Eğitilebilir parametre : {n_params:,}")
    print(f"Eğitim başlıyor → {EPOCHS} epoch | batch={BATCH_SIZE} | lr={LR}\n")
    print(f"{'Epoch':>5} | {'Tr-Loss':>8} | {'Val-Loss':>8} | {'Acc':>7} | {'AUC':>7} | {'EER':>7}")
    print("-" * 55)

    history = {k: [] for k in ("train_loss", "val_loss", "val_acc", "val_auc", "val_eer")}
    best_auc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0

        for xa, xb, lbl in train_loader:
            xa, xb, lbl = xa.to(DEVICE), xb.to(DEVICE), lbl.to(DEVICE)
            optim.zero_grad()
            dist, _, _ = model(xa, xb)
            loss = loss_fn(dist, lbl)
            loss.backward()
            optim.step()
            epoch_loss += loss.item()

        sched.step()

        tr_loss               = epoch_loss / len(train_loader)
        val_loss, acc, roc_auc, eer, thr = evaluate(model, test_loader, loss_fn)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(acc)
        history["val_auc"].append(roc_auc)
        history["val_eer"].append(eer)

        print(f"{epoch:5d} | {tr_loss:8.4f} | {val_loss:8.4f} | {acc:7.4f} | {roc_auc:7.4f} | {eer:7.4f}")

        if roc_auc > best_auc:
            best_auc = roc_auc
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "signet_f_best.pth"))
            print(f"         ↑ En iyi model kaydedildi (AUC={best_auc:.4f})")

    # ── Final test ────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("En iyi model yükleniyor ve test ediliyor...")
    model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "signet_f_best.pth"),
                                     map_location=DEVICE))
    _, final_acc, final_auc, final_eer, final_thr = evaluate(model, test_loader, loss_fn)

    print(f"\n  Accuracy  : {final_acc:.4f}  ({final_acc*100:.2f}%)")
    print(f"  AUC       : {final_auc:.4f}")
    print(f"  EER       : {final_eer:.4f}  ({final_eer*100:.2f}%)")
    print(f"  Threshold : {final_thr:.4f}")

    # ── Grafikler ─────────────────────────────────────────────────────────────
    ep = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("SigNet-F — CEDAR Train/Test", fontsize=13)

    axes[0].plot(ep, history["train_loss"], label="Train")
    axes[0].plot(ep, history["val_loss"],   label="Val")
    axes[0].set_title("Contrastive Loss")
    axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(ep, history["val_acc"])
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylim(0, 1)

    axes[2].plot(ep, [e * 100 for e in history["val_eer"]])
    axes[2].set_title("EER (%) ↓")
    axes[2].set_xlabel("Epoch")

    plt.tight_layout()
    curve_path = os.path.join(SAVE_DIR, "training_curves.png")
    plt.savefig(curve_path, dpi=150)
    print(f"\nEğitim grafikleri kaydedildi → {curve_path}")
    print(f"Model ağırlıkları kaydedildi → {os.path.join(SAVE_DIR, 'signet_f_best.pth')}")


# ─── Giriş noktası ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
