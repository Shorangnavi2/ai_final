from pathlib import Path
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.action_models import ConfigurableCNN1D

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
GRAPH_DIR = RESULT_DIR / "graphs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 40


def augment_motion_batch(X: torch.Tensor) -> torch.Tensor:
    """기존 C5_Vel_Feature 학습 증강: 미세 가우시안 노이즈 + 시간축 시프트 (±2프레임)"""
    out = X + torch.randn_like(X) * 0.01
    shift = int(torch.randint(-2, 3, (1,)).item())
    if shift != 0:
        out = torch.roll(out, shifts=shift, dims=1)
    return out


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return f1s, float(np.mean(f1s))


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    num_classes = len(class_names)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    # 역빈도 클래스 가중치 (Weighted CrossEntropyLoss)
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=(len(X_train) % BATCH_SIZE == 1),
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    cfg = {
        "channels": [64, 32],
        "kernels": [7, 5],
        "dropout": 0.4,
        "pool": "avg",
        "use_velocity": True,
        "lr": 5e-4,
        "weight_decay": 5e-3,
    }

    model = ConfigurableCNN1D(
        in_features=99,
        num_classes=num_classes,
        channels=cfg["channels"],
        kernels=cfg["kernels"],
        dropout=cfg["dropout"],
        pool=cfg["pool"],
        use_velocity=cfg["use_velocity"],
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_f1, best_acc, best_loss, best_epoch = -1.0, -1.0, float("inf"), 0
    best_class_f1 = [0.0] * num_classes

    print(f"\n=== Training Final 1D-CNN (C5_Vel_Feature) on {device} ===")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss, tr_corr, tr_tot = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            X = augment_motion_batch(X)

            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * len(y)
            tr_corr += (logits.argmax(1) == y).sum().item()
            tr_tot += len(y)

        scheduler.step()

        model.eval()
        va_loss, va_corr, va_tot = 0.0, 0, 0
        va_trues, va_preds = [], []
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                loss = criterion(logits, y)
                preds = logits.argmax(1)
                va_loss += loss.item() * len(y)
                va_corr += (preds == y).sum().item()
                va_tot += len(y)
                va_trues.append(y.cpu().numpy())
                va_preds.append(preds.cpu().numpy())

        y_t = np.concatenate(va_trues)
        y_p = np.concatenate(va_preds)
        c_f1, macro_f1 = compute_macro_f1(y_t, y_p, num_classes)

        t_loss, v_loss = tr_loss / tr_tot, va_loss / va_tot
        t_acc, v_acc = tr_corr / tr_tot, va_corr / va_tot

        hist["train_loss"].append(t_loss)
        hist["val_loss"].append(v_loss)
        hist["train_acc"].append(t_acc)
        hist["val_acc"].append(v_acc)
        hist["val_f1"].append(macro_f1)

        is_better = (
            (macro_f1 > best_f1)
            or (macro_f1 == best_f1 and v_acc > best_acc)
            or (macro_f1 == best_f1 and v_acc == best_acc and v_loss < best_loss)
        )
        if is_better:
            best_f1, best_acc, best_loss, best_epoch = macro_f1, v_acc, v_loss, epoch
            best_class_f1 = c_f1
            torch.save(model.state_dict(), MODEL_DIR / "final_cnn1d.pth")

        if epoch % 10 == 0 or epoch == best_epoch:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | TrLoss {t_loss:.4f} | VaLoss {v_loss:.4f} "
                f"| VaAcc {v_acc:.4f} | MacroF1 {macro_f1:.4f}"
            )

    print(f"\n[Done] Best Epoch: {best_epoch:02d} | Val Acc: {best_acc:.4f} | Macro F1: {best_f1:.4f} | Val Loss: {best_loss:.4f}")
    for cname, f1v in zip(class_names, best_class_f1):
        print(f"  - {cname:<14}: F1 = {f1v:.4f}")

    meta = {
        "config": cfg,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_acc, 4),
        "best_val_f1": round(best_f1, 4),
        "best_val_loss": round(best_loss, 4),
        "per_class_f1": {c: round(v, 4) for c, v in zip(class_names, best_class_f1)},
        "history": hist,
    }
    with open(RESULT_DIR / "final_cnn_history.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    ep = np.arange(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(f"Final 1D-CNN (C5_Vel_Feature) | Best Ep={best_epoch}, F1={best_f1:.3f}", fontweight="bold")
    axes[0].plot(ep, hist["train_loss"], label="Train Loss", color="#8d99ae")
    axes[0].plot(ep, hist["val_loss"], label="Val Loss", color="#0077b6", linewidth=2)
    axes[0].axvline(best_epoch, color="#e63946", linestyle="--", alpha=0.7)
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, hist["val_acc"], label=f"Val Acc (best={best_acc:.3f})", color="#2a9d8f", linewidth=2)
    axes[1].plot(ep, hist["val_f1"], label=f"Val Macro F1 (best={best_f1:.3f})", color="#0077b6", linewidth=2)
    axes[1].axvline(best_epoch, color="#e63946", linestyle="--", alpha=0.7)
    axes[1].set_title("Validation Accuracy & Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "04_final_cnn_training.png", dpi=180)
    plt.show()


if __name__ == "__main__":
    main()