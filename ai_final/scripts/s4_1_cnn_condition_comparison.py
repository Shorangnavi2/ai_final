from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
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

BATCH_SIZE = 16
EPOCHS = 40
SEED = 42


def compute_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return f1s, float(np.mean(f1s))


def augment_batch(X: torch.Tensor, noise_std: float = 0.015, max_shift: int = 2) -> torch.Tensor:
    """학습 배치 전용 미세 가우시안 노이즈 + 랜덤 시간 시프트 증강"""
    out = X + torch.randn_like(X) * noise_std
    if max_shift > 0:
        shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        if shift != 0:
            out = torch.roll(out, shifts=shift, dims=1)
    return out


def run_cnn_setting(name, cfg, train_loader, val_loader, in_features, num_classes, class_weights, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model = ConfigurableCNN1D(
        in_features=in_features,
        num_classes=num_classes,
        channels=cfg["channels"],
        kernels=cfg["kernels"],
        dropout=cfg["dropout"],
        pool=cfg["pool"],
        use_velocity=cfg["use_velocity"],
    ).to(device)

    weight_tensor = class_weights.to(device) if cfg["use_class_weight"] else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_f1, best_acc, best_loss, best_epoch = -1.0, -1.0, float("inf"), 0
    best_state = None
    best_class_f1 = [0.0] * num_classes

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss, tr_corr, tr_tot = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            if cfg["use_aug"]:
                X = augment_batch(X, noise_std=0.015, max_shift=2)

            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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

        y_true_np = np.concatenate(va_trues)
        y_pred_np = np.concatenate(va_preds)
        c_f1, macro_f1 = compute_class_metrics(y_true_np, y_pred_np, num_classes)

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
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_acc_at_best = hist["train_acc"][best_epoch - 1]
    summary = {
        "setting": name,
        "best_val_acc": round(best_acc, 4),
        "best_val_f1": round(best_f1, 4),
        "min_val_loss": round(min(hist["val_loss"]), 4),
        "train_acc_at_best": round(train_acc_at_best, 4),
        "overfit_gap": round(train_acc_at_best - best_acc, 4),
        "best_epoch": best_epoch,
        "per_class_f1": [round(v, 4) for v in best_class_f1],
    }
    print(
        f"[{name:16s}] Val Acc: {best_acc:.4f} | Macro F1: {best_f1:.4f} (ep {best_epoch:02d}) | "
        f"Min Val Loss: {min(hist['val_loss']):.4f} | Gap: {summary['overfit_gap']:+.4f}"
    )
    return summary, hist, best_state


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    num_classes = len(class_names)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    in_features = int(X_train.shape[2])

    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32)

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    drop_last = (len(train_ds) % BATCH_SIZE == 1)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    settings = {
        "C0_Ref_C3": {
            "channels": [64, 32], "kernels": [5, 3], "dropout": 0.4, "pool": "avg",
            "lr": 1e-3, "weight_decay": 1e-3, "use_aug": False, "use_class_weight": False, "use_velocity": False,
        },
        "C1_LowerLR": {
            "channels": [64, 32], "kernels": [5, 3], "dropout": 0.45, "pool": "avg",
            "lr": 5e-4, "weight_decay": 5e-3, "use_aug": False, "use_class_weight": False, "use_velocity": False,
        },
        "C2_Wide_LowLR": {
            "channels": [64, 32], "kernels": [7, 5], "dropout": 0.45, "pool": "avg",
            "lr": 5e-4, "weight_decay": 5e-3, "use_aug": False, "use_class_weight": False, "use_velocity": False,
        },
        "C3_Aug_Noise": {
            "channels": [64, 32], "kernels": [7, 5], "dropout": 0.45, "pool": "avg",
            "lr": 5e-4, "weight_decay": 5e-3, "use_aug": True, "use_class_weight": False, "use_velocity": False,
        },
        "C4_Aug_Weight": {
            "channels": [64, 32], "kernels": [7, 5], "dropout": 0.45, "pool": "avg",
            "lr": 5e-4, "weight_decay": 5e-3, "use_aug": True, "use_class_weight": True, "use_velocity": False,
        },
        "C5_Vel_Feature": {
            "channels": [64, 32], "kernels": [7, 5], "dropout": 0.45, "pool": "avg",
            "lr": 5e-4, "weight_decay": 5e-3, "use_aug": True, "use_class_weight": True, "use_velocity": True,
        },
    }

    print(f"=== Step 4-1 (Round 2): 1D-CNN Refined Setting Comparison (Device: {device}, Epochs: {EPOCHS}) ===\n")
    summaries, histories, states = [], {}, {}
    for name, cfg in settings.items():
        s, h, st = run_cnn_setting(name, cfg, train_loader, val_loader, in_features, num_classes, class_weights, device)
        summaries.append(s)
        histories[name] = h
        states[name] = st

    df_view = pd.DataFrame([{k: v for k, v in s.items() if k != "per_class_f1"} for s in summaries])
    df_view = df_view.sort_values(by=["best_val_f1", "best_val_acc", "min_val_loss"], ascending=[False, False, True])
    best_name = df_view.iloc[0]["setting"]
    best_summary = next(s for s in summaries if s["setting"] == best_name)

    print("\n=== Step 4-1 (Round 2): 1D-CNN 최종 순위 (Macro F1 우선) ===")
    print(df_view.to_string(index=False))
    print(f"\n>>> 최종 선정 1D-CNN 설정: [{best_name}] (Val Acc: {best_summary['best_val_acc']:.4f}, Macro F1: {best_summary['best_val_f1']:.4f})")
    print("    클래스별 F1:", dict(zip(class_names, best_summary["per_class_f1"])))

    df_view.to_csv(RESULT_DIR / "04_1_cnn_setting_comparison_v2.csv", index=False, encoding="utf-8-sig")
    with open(RESULT_DIR / "best_cnn_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_setting": best_name,
                "in_features": in_features,
                "num_classes": num_classes,
                "config": settings[best_name],
                "metrics": best_summary,
                "class_names": class_names,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    torch.save(states[best_name], MODEL_DIR / "best_cnn1d_tuned.pth")

    names = list(settings.keys())
    val_accs = [next(s["best_val_acc"] for s in summaries if s["setting"] == n) for n in names]
    val_f1s = [next(s["best_val_f1"] for s in summaries if s["setting"] == n) for n in names]
    tr_accs = [next(s["train_acc_at_best"] for s in summaries if s["setting"] == n) for n in names]
    val_losses = [next(s["min_val_loss"] for s in summaries if s["setting"] == n) for n in names]
    ep = np.arange(1, EPOCHS + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Step 4-1 (Round 2): 1D-CNN Refined Comparison (Best: {best_name})", fontsize=14, fontweight="bold")

    x = np.arange(len(names))
    w = 0.25
    axes[0, 0].bar(x - w, tr_accs, width=w, label="Train Acc (at Best)", color="#94a3b8")
    axes[0, 0].bar(x, val_accs, width=w, label="Best Val Acc", color="#0077b6")
    axes[0, 0].bar(x + w, val_f1s, width=w, label="Best Val Macro F1", color="#2a9d8f")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(names, rotation=20, ha="right")
    axes[0, 0].set_ylim(0, 1.12)
    axes[0, 0].set_title("1. Train Acc vs Val Acc & Macro F1")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.3)

    bar_colors = ["#0077b6" if n == best_name else "#cbd5e1" for n in names]
    bars = axes[0, 1].bar(names, val_losses, color=bar_colors)
    axes[0, 1].set_title("2. Minimum Validation Loss (Lower = Better)")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].grid(axis="y", alpha=0.3)
    for b in bars:
        axes[0, 1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    for n in names:
        lw = 2.5 if n == best_name else 1.3
        ls = "-" if n == best_name else "--"
        axes[1, 0].plot(ep, histories[n]["val_f1"], label=n, linewidth=lw, linestyle=ls)
    axes[1, 0].set_title("3. Validation Macro F1 Curves")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Macro F1")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    for n in names:
        lw = 2.5 if n == best_name else 1.3
        ls = "-" if n == best_name else "--"
        axes[1, 1].plot(ep, histories[n]["val_loss"], label=n, linewidth=lw, linestyle=ls)
    axes[1, 1].set_title("4. Validation Loss Curves (Stabilized)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Val Loss")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_img = GRAPH_DIR / "04_1_cnn_setting_comparison_v2.png"
    plt.savefig(out_img, dpi=180)
    print(f"Saved Step 4-1 (Round 2) graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()