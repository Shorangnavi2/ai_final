from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
GRAPH_DIR = RESULT_DIR / "graphs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 40
SEED = 42


class ConfigurableMLP(nn.Module):
    """은닉층 구조, BatchNorm, Dropout, 활성화 함수를 조건별로 조합하는 MLP"""
    def __init__(self, input_size, num_classes, hidden_dims=(128, 64), use_bn=False, dropout=0.0, act="relu"):
        super().__init__()
        act_map = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
        act_layer = act_map[act]

        layers = [nn.Flatten()]
        in_dim = input_size
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            if use_bn:
                layers.append(nn.BatchNorm1d(h))
            layers.append(act_layer())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """클래스 불균형을 공정하게 반영하는 Macro F1-Score (외부 패키지 의존 없음)"""
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def run_setting(name, cfg, train_loader, val_loader, input_size, num_classes, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model = ConfigurableMLP(
        input_size=input_size,
        num_classes=num_classes,
        hidden_dims=cfg["hidden_dims"],
        use_bn=cfg["use_bn"],
        dropout=cfg["dropout"],
        act=cfg["act"],
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    if cfg["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        if cfg["use_scheduler"]
        else None
    )

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        # 1) Train
        model.train()
        tr_loss, tr_corr, tr_tot = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_corr += (logits.argmax(1) == y).sum().item()
            tr_tot += len(y)

        if scheduler is not None:
            scheduler.step()

        # 2) Validation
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

        t_loss, v_loss = tr_loss / tr_tot, va_loss / va_tot
        t_acc, v_acc = tr_corr / tr_tot, va_corr / va_tot
        v_f1 = compute_macro_f1(y_true_np, y_pred_np, num_classes)

        hist["train_loss"].append(t_loss)
        hist["val_loss"].append(v_loss)
        hist["train_acc"].append(t_acc)
        hist["val_acc"].append(v_acc)
        hist["val_f1"].append(v_f1)

        # Macro F1 우선, 동점 시 Val Acc -> 낮은 Val Loss 기준 베스트 모델 저장
        is_better = (
            (v_f1 > best_val_f1)
            or (v_f1 == best_val_f1 and v_acc > best_val_acc)
            or (v_f1 == best_val_f1 and v_acc == best_val_acc and v_loss < best_val_loss)
        )
        if is_better:
            best_val_f1 = v_f1
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_acc_at_best = hist["train_acc"][best_epoch - 1]
    gap = train_acc_at_best - best_val_acc
    summary = {
        "setting": name,
        "best_val_acc": round(best_val_acc, 4),
        "best_val_f1": round(best_val_f1, 4),
        "min_val_loss": round(min(hist["val_loss"]), 4),
        "train_acc_at_best": round(train_acc_at_best, 4),
        "overfit_gap": round(gap, 4),
        "best_epoch": best_epoch,
    }
    print(
        f"[{name:16s}] Val Acc: {best_val_acc:.4f} | Macro F1: {best_val_f1:.4f} (ep {best_epoch:02d}) | "
        f"Min Val Loss: {min(hist['val_loss']):.4f} | Gap: {gap:+.4f}"
    )
    return summary, hist, best_state


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 4-0: MLP Setting Comparison (Device: {device}, Epochs: {EPOCHS}) ===\n")

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    num_classes = len(labels)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    input_size = int(X_train.shape[1] * X_train.shape[2])

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))

    # BatchNorm1d 사용 시 마지막 배치 크기가 1이 되는 오류 방지
    drop_last = (len(train_ds) % BATCH_SIZE == 1)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    settings = {
        "M0_Baseline": {
            "hidden_dims": [128, 64], "use_bn": False, "dropout": 0.0, "act": "relu",
            "optimizer": "adam", "lr": 1e-3, "weight_decay": 0.0,
            "use_scheduler": False, "label_smoothing": 0.0,
        },
        "M1_Tanh_Act": {
            "hidden_dims": [128, 64], "use_bn": False, "dropout": 0.0, "act": "tanh",
            "optimizer": "adam", "lr": 1e-3, "weight_decay": 0.0,
            "use_scheduler": False, "label_smoothing": 0.0,
        },
        "M2_Dropout_WD": {
            "hidden_dims": [128, 64], "use_bn": False, "dropout": 0.3, "act": "relu",
            "optimizer": "adam", "lr": 1e-3, "weight_decay": 1e-4,
            "use_scheduler": False, "label_smoothing": 0.0,
        },
        "M3_BatchNorm": {
            "hidden_dims": [128, 64], "use_bn": True, "dropout": 0.3, "act": "relu",
            "optimizer": "adam", "lr": 1e-3, "weight_decay": 1e-4,
            "use_scheduler": False, "label_smoothing": 0.0,
        },
        "M4_AdamW_Cosine": {
            "hidden_dims": [128, 64], "use_bn": True, "dropout": 0.3, "act": "gelu",
            "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-3,
            "use_scheduler": True, "label_smoothing": 0.1,
        },
        "M5_Wider_MLP": {
            "hidden_dims": [256, 128, 64], "use_bn": True, "dropout": 0.3, "act": "gelu",
            "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-3,
            "use_scheduler": True, "label_smoothing": 0.1,
        },
    }

    summaries, histories, states = [], {}, {}
    for name, cfg in settings.items():
        s, h, st = run_setting(name, cfg, train_loader, val_loader, input_size, num_classes, device)
        summaries.append(s)
        histories[name] = h
        states[name] = st

    df = pd.DataFrame(summaries).sort_values(
        by=["best_val_f1", "best_val_acc", "min_val_loss"],
        ascending=[False, False, True],
    )
    best_name = df.iloc[0]["setting"]

    print("\n=== Step 4-0: MLP 학습 설정별 최종 순위 (Macro F1 우선) ===")
    print(df.to_string(index=False))
    print(
        f"\n>>> 최종 선정 MLP 설정: [{best_name}] "
        f"(Val Acc: {df.iloc[0]['best_val_acc']:.4f}, Macro F1: {df.iloc[0]['best_val_f1']:.4f})"
    )

    # 1) 요약 CSV, 확정 설정 JSON, 최적 가중치 저장
    csv_path = RESULT_DIR / "04_0_mlp_setting_comparison.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    cfg_path = RESULT_DIR / "best_mlp_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_setting": best_name,
                "input_size": input_size,
                "num_classes": num_classes,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "config": settings[best_name],
                "metrics": df.iloc[0].to_dict(),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    torch.save(states[best_name], MODEL_DIR / "best_mlp_tuned.pth")
    print(f"Saved best MLP config -> {cfg_path.relative_to(ROOT)}")
    print(f"Saved best MLP weights -> {(MODEL_DIR / 'best_mlp_tuned.pth').relative_to(ROOT)}")

    # 2) 2x2 비교 그래프 저장
    names = list(settings.keys())
    val_accs = [next(s["best_val_acc"] for s in summaries if s["setting"] == n) for n in names]
    val_f1s = [next(s["best_val_f1"] for s in summaries if s["setting"] == n) for n in names]
    tr_accs = [next(s["train_acc_at_best"] for s in summaries if s["setting"] == n) for n in names]
    val_losses = [next(s["min_val_loss"] for s in summaries if s["setting"] == n) for n in names]
    ep = np.arange(1, EPOCHS + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Step 4-0: MLP Training Setting Comparison (Best: {best_name})", fontsize=14, fontweight="bold")

    # (1) Train Acc vs Val Acc vs Val Macro F1
    x = np.arange(len(names))
    w = 0.25
    axes[0, 0].bar(x - w, tr_accs, width=w, label="Train Acc (at Best)", color="#94a3b8")
    axes[0, 0].bar(x, val_accs, width=w, label="Best Val Acc", color="#0077b6")
    axes[0, 0].bar(x + w, val_f1s, width=w, label="Best Val Macro F1", color="#2a9d8f")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(names, rotation=20, ha="right")
    axes[0, 0].set_ylim(0, 1.12)
    axes[0, 0].set_title("1. Train Acc vs Val Acc & Macro F1 (Overfit Check)")
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.3)

    # (2) 최저 Val Loss 비교
    bar_colors = ["#0077b6" if n == best_name else "#cbd5e1" for n in names]
    bars = axes[0, 1].bar(names, val_losses, color=bar_colors)
    axes[0, 1].set_title("2. Minimum Validation Loss (Lower = Better)")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].grid(axis="y", alpha=0.3)
    for b in bars:
        axes[0, 1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    # (3) Epoch별 Validation Accuracy 곡선
    for n in names:
        lw = 2.5 if n == best_name else 1.3
        ls = "-" if n == best_name else "--"
        axes[1, 0].plot(ep, histories[n]["val_acc"], label=n, linewidth=lw, linestyle=ls)
    axes[1, 0].set_title("3. Validation Accuracy Curves Across Settings")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Val Accuracy")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    # (4) Epoch별 Validation Loss 곡선
    for n in names:
        lw = 2.5 if n == best_name else 1.3
        ls = "-" if n == best_name else "--"
        axes[1, 1].plot(ep, histories[n]["val_loss"], label=n, linewidth=lw, linestyle=ls)
    axes[1, 1].set_title("4. Validation Loss Curves Across Settings")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Val Loss")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_img = GRAPH_DIR / "04_0_mlp_setting_comparison.png"
    plt.savefig(out_img, dpi=180)
    print(f"Saved Step 4-0 comparison graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()