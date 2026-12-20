from pathlib import Path
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.action_models import PostExamCNN1D

DATA_DIR = ROOT / "data" / "dataset"
TEST_DIR = ROOT / "data" / "test_processed"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
SEQ_LENGTH, STRIDE = 30, 15


def make_windows(seq: np.ndarray, seq_len=30, stride=15) -> np.ndarray:
    T = len(seq)
    if T < seq_len:
        seq = np.concatenate([seq, np.repeat(seq[-1:], seq_len - T, axis=0)], axis=0)
        T = seq_len
    starts = list(range(0, T - seq_len + 1, stride))
    if not starts or starts[-1] != T - seq_len:
        starts.append(T - seq_len)
    return np.asarray([seq[s : s + seq_len].reshape(seq_len, -1) for s in starts], dtype=np.float32)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    valid_labels = set(class_names + ["unknown"])

    with open(RES_DIR / "postexam_cnn_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = PostExamCNN1D(
        in_features=99,
        num_classes=len(class_names),
        channels=tuple(cfg.get("channels", [64, 32])),
        kernels=tuple(cfg.get("kernels", [7, 5])),
        dropout=cfg.get("dropout", 0.4),
        arm_lat_weight=cfg.get("arm_lat_weight", 1.5),
        use_arm_lateral=cfg.get("use_arm_lateral", True),
        use_class_intrinsic=cfg.get("use_class_intrinsic", True),
    ).to(device)
    model.load_state_dict(torch.load(CKPT_DIR / "final_cnn1d_postexam.pth", map_location=device, weights_only=True))
    model.eval()

    # 1. Train 기준 Centroid & 공분산 역행렬(Mahalanobis용) 계산
    with torch.no_grad():
        tr_feats = model.extract_features(torch.tensor(X_train, dtype=torch.float32, device=device)).cpu().numpy()
        val_x = torch.tensor(X_val, dtype=torch.float32, device=device)
        val_feats = model.extract_features(val_x).cpu().numpy()
        val_logits = model.fc(torch.tensor(val_feats, device=device)).cpu().numpy()

    C, D = len(class_names), tr_feats.shape[1]
    means = np.stack([tr_feats[y_train == c].mean(axis=0) for c in range(C)], axis=0)
    means_norm = means / (np.linalg.norm(means, axis=1, keepdims=True) + 1e-8)

    diff = tr_feats - means[y_train]
    cov = (diff.T @ diff) / len(tr_feats) + 1e-3 * np.eye(D)
    inv_cov = np.linalg.inv(cov)

    def maha_score(f_vec, c_id):
        d = f_vec - means[c_id]
        return -float(np.sqrt(max(0.0, d @ inv_cov @ d)))  # 클수록 정상(In-Distribution)

    def energy_score(logits_2d):
        m = logits_2d.max(axis=1, keepdims=True)
        return float((m[:, 0] + np.log(np.exp(logits_2d - m).sum(axis=1))).mean())

    # Val 정답 샘플 기준 점수 분포 (누수 없는 임계값 보정용)
    val_preds = val_logits.argmax(axis=1)
    val_scores = {"energy": [], "cos": [], "maha": []}
    for i in range(len(y_val)):
        if val_preds[i] != y_val[i]:
            continue
        c = val_preds[i]
        val_scores["energy"].append(energy_score(val_logits[i : i + 1]))
        fn = val_feats[i] / (np.linalg.norm(val_feats[i]) + 1e-8)
        val_scores["cos"].append(float(fn @ means_norm[c]))
        val_scores["maha"].append(maha_score(val_feats[i], c))

    # 2. Test 30클립 지표 추출
    rows = []
    with torch.no_grad():
        for cls_dir in sorted(TEST_DIR.iterdir()):
            if not cls_dir.is_dir() or cls_dir.name not in valid_labels:
                continue
            for npy_path in sorted(cls_dir.glob("*.npy")):
                wins = make_windows(np.load(npy_path), SEQ_LENGTH, STRIDE)
                x = torch.tensor(wins, dtype=torch.float32, device=device)
                feats = model.extract_features(x)
                logits = model.fc(feats)
                probs = F.softmax(logits, dim=-1).cpu().numpy()

                # 기존 상위 50% 기준 예측 클래스
                k = max(1, int(np.ceil(len(probs) * 0.5)))
                top_idx = np.argsort(probs.max(axis=1))[-k:]
                agg_prob = probs[top_idx].mean(axis=0)
                pred_id = int(agg_prob.argmax())

                # 전체 윈도우 기준 OOD 점수
                all_feat = feats.mean(dim=0).cpu().numpy()
                all_feat_n = all_feat / (np.linalg.norm(all_feat) + 1e-8)
                all_win_preds = probs.argmax(axis=1)

                rows.append({
                    "file": npy_path.name,
                    "true": cls_dir.name,
                    "pred_cls": class_names[pred_id],
                    "conf": float(agg_prob[pred_id]),
                    "energy": energy_score(logits.cpu().numpy()),
                    "cos": float(all_feat_n @ means_norm[pred_id]),
                    "maha": maha_score(all_feat, pred_id),
                    "consist": float((all_win_preds == pred_id).mean()),
                })

    print("=== Unknown 5클립 vs Known 정답 20클립 점수 비교 ===")
    knw_ok = [r for r in rows if r["true"] != "unknown" and r["pred_cls"] == r["true"]]
    unk = [r for r in rows if r["true"] == "unknown"]
    for key in ["energy", "cos", "maha", "consist"]:
        k_vals = [r[key] for r in knw_ok]
        u_vals = [r[key] for r in unk]
        print(f"  {key:<8} | Known(정답) 평균={np.mean(k_vals):6.3f} (최소={np.min(k_vals):6.3f}) | Unknown 평균={np.mean(u_vals):6.3f} (최대={np.max(u_vals):6.3f})")

    print("\n=== Val 분위수 기반(누수 없음) OOD 성능 시뮬레이션 ===")
    for key in ["energy", "cos", "maha"]:
        for pct in [5, 10, 15, 20]:
            th = float(np.percentile(val_scores[key], pct))
            tot = np.mean([
                (r["true"] == "unknown" and r[key] < th) or
                (r["true"] != "unknown" and r[key] >= th and r["pred_cls"] == r["true"])
                for r in rows
            ]) * 100
            k_acc = np.mean([r[key] >= th and r["pred_cls"] == r["true"] for r in rows if r["true"] != "unknown"]) * 100
            u_acc = np.mean([r[key] < th for r in unk]) * 100
            print(f"  {key:<7} (Val {pct:2d}% th={th:6.3f}) -> Total={tot:5.1f}% | Known={k_acc:5.1f}% | Unk={u_acc:5.1f}%")

    print("\n=== 전체 윈도우 일관성(consist) 기반 시뮬레이션 ===")
    for th in [0.50, 0.60, 0.70, 0.80, 0.90]:
        tot = np.mean([
            (r["true"] == "unknown" and r["consist"] < th) or
            (r["true"] != "unknown" and r["consist"] >= th and r["pred_cls"] == r["true"])
            for r in rows
        ]) * 100
        k_acc = np.mean([r["consist"] >= th and r["pred_cls"] == r["true"] for r in rows if r["true"] != "unknown"]) * 100
        u_acc = np.mean([r["consist"] < th for r in unk]) * 100
        print(f"  consist (th={th:.2f})          -> Total={tot:5.1f}% | Known={k_acc:5.1f}% | Unk={u_acc:5.1f}%")


if __name__ == "__main__":
    main()