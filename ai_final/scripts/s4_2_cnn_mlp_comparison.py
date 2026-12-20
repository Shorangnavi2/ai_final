from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.action_models import ConfigurableMLP, ConfigurableCNN1D

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
GRAPH_DIR = RESULT_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def compute_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return f1s, float(np.mean(f1s))


def evaluate_model(model, X_val_t, y_val_t, num_classes, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        logits = model(X_val_t.to(device))
        loss = float(criterion(logits, y_val_t.to(device)).item())
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

    y_true = y_val_t.numpy()
    acc = float(np.mean(preds == y_true))
    per_class_f1, macro_f1 = compute_class_metrics(y_true, preds, num_classes)
    avg_conf = float(probs.max(axis=1).mean())
    return {
        "val_acc": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "val_loss": round(loss, 4),
        "avg_conf": round(avg_conf, 4),
        "per_class_f1": [round(v, 4) for v in per_class_f1],
        "preds": preds,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    num_classes = len(class_names)

    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    # 1) 최적 MLP 설정 및 가중치 로드
    with open(RESULT_DIR / "best_mlp_config.json", "r", encoding="utf-8") as f:
        mlp_meta = json.load(f)
    mlp_name = mlp_meta["selected_setting"]
    m_cfg = mlp_meta["config"]
    mlp_model = ConfigurableMLP(
        input_size=mlp_meta["input_size"],
        num_classes=num_classes,
        hidden_dims=m_cfg["hidden_dims"],
        use_bn=m_cfg["use_bn"],
        dropout=m_cfg["dropout"],
        act=m_cfg["act"],
    ).to(device)
    mlp_model.load_state_dict(torch.load(MODEL_DIR / "best_mlp_tuned.pth", map_location=device, weights_only=True))

    # 2) 최적 1D-CNN 설정 및 가중치 로드
    with open(RESULT_DIR / "best_cnn_config.json", "r", encoding="utf-8") as f:
        cnn_meta = json.load(f)
    cnn_name = cnn_meta["selected_setting"]
    c_cfg = cnn_meta["config"]
    cnn_model = ConfigurableCNN1D(
        in_features=cnn_meta["in_features"],
        num_classes=num_classes,
        channels=c_cfg["channels"],
        kernels=c_cfg["kernels"],
        dropout=c_cfg["dropout"],
        pool=c_cfg["pool"],
        use_velocity=c_cfg.get("use_velocity", False),
    ).to(device)
    cnn_model.load_state_dict(torch.load(MODEL_DIR / "best_cnn1d_tuned.pth", map_location=device, weights_only=True))

    # 3) 동일 Validation 셋 평가
    mlp_res = evaluate_model(mlp_model, X_val_t, y_val_t, num_classes, device)
    cnn_res = evaluate_model(cnn_model, X_val_t, y_val_t, num_classes, device)

    mlp_params = sum(p.numel() for p in mlp_model.parameters())
    cnn_params = sum(p.numel() for p in cnn_model.parameters())

    # 요약표 출력
    df_sum = pd.DataFrame([
        {
            "Model": f"Best MLP ({mlp_name})",
            "Params": mlp_params,
            "Val Acc": mlp_res["val_acc"],
            "Macro F1": mlp_res["macro_f1"],
            "Val Loss": mlp_res["val_loss"],
            "Avg Conf": mlp_res["avg_conf"],
        },
        {
            "Model": f"Best 1D-CNN ({cnn_name})",
            "Params": cnn_params,
            "Val Acc": cnn_res["val_acc"],
            "Macro F1": cnn_res["macro_f1"],
            "Val Loss": cnn_res["val_loss"],
            "Avg Conf": cnn_res["avg_conf"],
        },
    ])

    df_cls = pd.DataFrame({
        "Class": class_names,
        f"MLP ({mlp_name}) F1": mlp_res["per_class_f1"],
        f"1D-CNN ({cnn_name}) F1": cnn_res["per_class_f1"],
        "Diff (CNN - MLP)": [round(c - m, 4) for c, m in zip(cnn_res["per_class_f1"], mlp_res["per_class_f1"])],
    })

    print(f"\n=== Step 4-2: Best MLP ({mlp_name}) vs Best 1D-CNN ({cnn_name}) ===")
    print(df_sum.to_string(index=False))
    print("\n=== 클래스별 Validation F1-Score 비교 ===")
    print(df_cls.to_string(index=False))

    # 우세 모델 기록 (Macro F1 -> Val Acc -> 낮은 Val Loss 순)
    mlp_key = (mlp_res["macro_f1"], mlp_res["val_acc"], -mlp_res["val_loss"])
    cnn_key = (cnn_res["macro_f1"], cnn_res["val_acc"], -cnn_res["val_loss"])
    winner = "cnn1d_tuned" if cnn_key >= mlp_key else "mlp_tuned"
    print(f"\n>>> Validation 기준 우세 모델: [{winner}]")

    df_sum.to_csv(RESULT_DIR / "04_2_best_mlp_vs_cnn_summary.csv", index=False, encoding="utf-8-sig")
    df_cls.to_csv(RESULT_DIR / "04_2_best_mlp_vs_cnn_class_f1.csv", index=False, encoding="utf-8-sig")
    with open(RESULT_DIR / "best_final_model.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "winner_on_val": winner,
                "best_mlp_setting": mlp_name,
                "best_cnn_setting": cnn_name,
                "mlp_val": {k: v for k, v in mlp_res.items() if k != "preds"},
                "cnn_val": {k: v for k, v in cnn_res.items() if k != "preds"},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # 2x2 비교 그래프 저장
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Step 4-2: Best MLP ({mlp_name}) vs Best 1D-CNN ({cnn_name}) on Validation Set", fontsize=14, fontweight="bold")

    # (1) 전체 지표 비교 (Val Acc, Macro F1, Val Loss)
    m_labels = ["Val Acc", "Macro F1", "Val Loss"]
    x_m = np.arange(len(m_labels))
    b1 = axes[0, 0].bar(x_m - 0.18, [mlp_res["val_acc"], mlp_res["macro_f1"], mlp_res["val_loss"]], width=0.35, label=f"MLP ({mlp_name})", color="#f77f00")
    b2 = axes[0, 0].bar(x_m + 0.18, [cnn_res["val_acc"], cnn_res["macro_f1"], cnn_res["val_loss"]], width=0.35, label=f"1D-CNN ({cnn_name})", color="#0077b6")
    axes[0, 0].set_xticks(x_m)
    axes[0, 0].set_xticklabels(m_labels)
    axes[0, 0].set_ylim(0, 1.15)
    axes[0, 0].set_title("1. Overall Validation Metrics (Loss: Lower = Better)")
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # (2) 클래스별 F1 비교
    x_c = np.arange(num_classes)
    b3 = axes[0, 1].bar(x_c - 0.18, mlp_res["per_class_f1"], width=0.35, label=f"MLP ({mlp_name})", color="#f77f00")
    b4 = axes[0, 1].bar(x_c + 0.18, cnn_res["per_class_f1"], width=0.35, label=f"1D-CNN ({cnn_name})", color="#0077b6")
    axes[0, 1].set_xticks(x_c)
    axes[0, 1].set_xticklabels(class_names, rotation=20)
    axes[0, 1].set_ylim(0, 1.15)
    axes[0, 1].set_title("2. Per-Class Validation F1-Score")
    axes[0, 1].set_ylabel("F1-Score")
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].grid(axis="y", alpha=0.3)
    for bars in (b3, b4):
        for bar in bars:
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    # (3) Best MLP 혼동 행렬
    cm_mlp = confusion_matrix(y_val, mlp_res["preds"], labels=range(num_classes))
    ConfusionMatrixDisplay(cm_mlp, display_labels=class_names).plot(ax=axes[1, 0], cmap="Oranges", colorbar=False, xticks_rotation=20)
    axes[1, 0].set_title(f"3. Best MLP ({mlp_name}) Val Confusion Matrix")

    # (4) Best 1D-CNN 혼동 행렬
    cm_cnn = confusion_matrix(y_val, cnn_res["preds"], labels=range(num_classes))
    ConfusionMatrixDisplay(cm_cnn, display_labels=class_names).plot(ax=axes[1, 1], cmap="Blues", colorbar=False, xticks_rotation=20)
    axes[1, 1].set_title(f"4. Best 1D-CNN ({cnn_name}) Val Confusion Matrix")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_img = GRAPH_DIR / "04_2_best_mlp_vs_best_cnn.png"
    plt.savefig(out_img, dpi=180)
    print(f"Saved Step 4-2 comparison graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()