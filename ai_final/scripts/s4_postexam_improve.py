from pathlib import Path
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, classification_report

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.action_models import PostExamCNN1D

DATA_DIR = ROOT / "data" / "dataset"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
GRAPH_DIR = RES_DIR / "graphs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 40
BATCH_SIZE = 16
LR = 5e-4
WEIGHT_DECAY = 5e-3
ARM_LAT_WEIGHT = 1.3


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_motion_batch(X: torch.Tensor) -> torch.Tensor:
    """C5_Vel_Feature와 동일한 증강: 미세 가우시안 노이즈(0.01) + 시간축 시프트(±2프레임)"""
    out = X + torch.randn_like(X) * 0.01
    shift = int(torch.randint(-2, 3, (1,)).item())
    if shift != 0:
        out = torch.roll(out, shifts=shift, dims=1)
    return out


def evaluate_model(model, X_np, y_np, device, shuffle_frames=False):
    model.eval()
    X_eval = X_np.copy()
    if shuffle_frames:
        rng = np.random.default_rng(SEED)
        for i in range(len(X_eval)):
            perm = rng.permutation(X_eval.shape[1])
            X_eval[i] = X_eval[i, perm]

    with torch.no_grad():
        logits = model(torch.tensor(X_eval, dtype=torch.float32, device=device))
        preds = logits.argmax(dim=1).cpu().numpy()
    acc = float((preds == y_np).mean())
    macro_f1 = float(f1_score(y_np, preds, average="macro"))
    return acc, macro_f1, preds


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    counts = np.bincount(y_train, minlength=len(class_names)).astype(np.float32)
    weights = counts.sum() / (len(class_names) * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=(len(X_train) % BATCH_SIZE == 1),
    )

    model = PostExamCNN1D(
        in_features=99,
        num_classes=len(class_names),
        channels=(64, 32),
        kernels=(7, 5),
        dropout=0.4,
        arm_lat_weight=ARM_LAT_WEIGHT,
        use_arm_lateral=True,
        use_class_intrinsic=False,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1 = -1.0
    best_acc = -1.0
    best_loss = float("inf")
    best_ep = 0
    save_path = CKPT_DIR / "final_cnn1d_postexam.pth"
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    for ep in range(1, EPOCHS + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_motion_batch(xb)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * len(yb)
            tr_n += len(yb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.tensor(X_val, dtype=torch.float32, device=device))
            val_loss = float(criterion(val_logits, torch.tensor(y_val, dtype=torch.long, device=device)).item())
            val_preds = val_logits.argmax(dim=1).cpu().numpy()
        val_acc = float((val_preds == y_val).mean())
        val_f1 = float(f1_score(y_val, val_preds, average="macro"))

        hist["train_loss"].append(tr_loss_sum / tr_n)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["val_f1"].append(val_f1)

        is_better = (
            (val_f1 > best_f1)
            or (val_f1 == best_f1 and val_acc > best_acc)
            or (val_f1 == best_f1 and val_acc == best_acc and val_loss < best_loss)
        )
        if is_better:
            best_f1, best_acc, best_loss, best_ep = val_f1, val_acc, val_loss, ep
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    val_acc, val_f1, val_preds = evaluate_model(model, X_val, y_val, device, shuffle_frames=False)
    shuf_acc, shuf_f1, _ = evaluate_model(model, X_val, y_val, device, shuffle_frames=True)

    print(f"\n=== [방안 1: 경량 팔 가중치 {ARM_LAT_WEIGHT}x] PostExamCNN1D (Best Ep {best_ep}) ===")
    print(f"  - Normal Order   | Val Acc: {val_acc:.3f} | Macro F1: {val_f1:.3f} | Val Loss: {best_loss:.3f}")
    print(f"  - Shuffled Order | Val Acc: {shuf_acc:.3f} | Macro F1: {shuf_f1:.3f}  <-- [3번 답안 입증]")
    print("\n--- Class-wise Report (Val) ---")
    print(classification_report(y_val, val_preds, target_names=class_names, digits=3))

    cfg = {
        "model_class": "PostExamCNN1D",
        "channels": [64, 32],
        "kernels": [7, 5],
        "dropout": 0.4,
        "arm_lat_weight": ARM_LAT_WEIGHT,
        "use_arm_lateral": True,
        "use_class_intrinsic": False,
        "best_epoch": best_ep,
        "val_acc": round(val_acc, 4),
        "val_macro_f1": round(val_f1, 4),
        "val_loss": round(best_loss, 4),
        "shuffled_val_acc": round(shuf_acc, 4),
        "shuffled_val_f1": round(shuf_f1, 4),
    }
    with open(RES_DIR / "postexam_cnn_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    epochs_arr = np.arange(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(f"Post-Exam Light Weighting (Arm Vel {ARM_LAT_WEIGHT}x, Best Ep {best_ep})", fontsize=13, fontweight="bold")

    axes[0].plot(epochs_arr, hist["train_loss"], label="Train Loss")
    axes[0].plot(epochs_arr, hist["val_loss"], label=f"Val Loss (best={best_loss:.3f})")
    axes[0].axvline(best_ep, color="gray", linestyle="--", alpha=0.6)
    axes[0].set_title("1. Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_arr, hist["val_acc"], label=f"Val Acc (best={val_acc:.3f})")
    axes[1].plot(epochs_arr, hist["val_f1"], label=f"Val Macro F1 (best={val_f1:.3f})")
    axes[1].axvline(best_ep, color="gray", linestyle="--", alpha=0.6)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("2. Val Acc & Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    bars = axes[2].bar(["Normal Order", "Shuffled Frames"], [val_acc, shuf_acc], color=["#0077b6", "#d62828"], width=0.5)
    axes[2].set_ylim(0, 1.12)
    axes[2].set_title("3. Temporal Order Sensitivity (Q3)")
    axes[2].set_ylabel("Validation Accuracy")
    axes[2].grid(axis="y", alpha=0.3)
    for b in bars:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontweight="bold")

    plt.tight_layout()
    out_graph = GRAPH_DIR / "04_postexam_training.png"
    plt.savefig(out_graph, dpi=180)
    print(f"Saved model -> {save_path}")
    print(f"Saved graph -> {out_graph.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()