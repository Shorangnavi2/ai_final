from pathlib import Path
import sys
import json
import csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.action_models import ConfigurableCNN1D, PostExamCNN1D

DATA_DIR = ROOT / "data" / "dataset"
PROC_TRAIN_DIR = ROOT / "data" / "processed"
TEST_DIR = ROOT / "data" / "test_processed"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
GRAPH_DIR = RES_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LENGTH = 30
STRIDE = 15
CONF_THRESH = 0.45


def make_windows(seq: np.ndarray, seq_len=30, stride=15) -> np.ndarray:
    T = len(seq)
    if T < seq_len:
        pad = np.repeat(seq[-1:], seq_len - T, axis=0)
        seq = np.concatenate([seq, pad], axis=0)
        T = seq_len
    starts = list(range(0, T - seq_len + 1, stride))
    if not starts or starts[-1] != T - seq_len:
        starts.append(T - seq_len)
    wins = [seq[s : s + seq_len].reshape(seq_len, -1) for s in starts]
    return np.asarray(wins, dtype=np.float32)


def _angle_deg_seq(seq: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    ba = seq[:, a] - seq[:, b]
    bc = seq[:, c] - seq[:, b]
    cos_v = np.sum(ba * bc, axis=-1) / (
        np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-8
    )
    return np.degrees(np.arccos(np.clip(cos_v, -1.0, 1.0)))


def extract_lower_body_kinematics(seq: np.ndarray):
    """
    클립 단위 하체 물리 지표 + 회전 불변 3D 보폭 점수(lunge_spread_score) 추출
    - lunge_spread_score가 작을수록 스쿼트, 클수록 런지
    """
    l_knee = _angle_deg_seq(seq, 23, 25, 27)
    r_knee = _angle_deg_seq(seq, 24, 26, 28)
    min_knee_per_frame = np.minimum(l_knee, r_knee)
    deepest_knee_deg = float(np.percentile(min_knee_per_frame, 5))

    pelvis_y = 0.5 * (seq[:, 23, 1] + seq[:, 24, 1])
    pelvis_drop_m = float(np.percentile(pelvis_y, 95) - np.percentile(pelvis_y, 5))

    # 최하점(하강) 구간 프레임 (골반 하위 20%)
    low_mask = pelvis_y <= np.percentile(pelvis_y, 20)
    if not np.any(low_mask):
        low_mask = np.ones(len(seq), dtype=bool)
    low_seq = seq[low_mask]

    l_thigh = np.linalg.norm(low_seq[:, 23] - low_seq[:, 25], axis=-1)
    r_thigh = np.linalg.norm(low_seq[:, 24] - low_seq[:, 26], axis=-1)
    thigh_len = 0.5 * (l_thigh + r_thigh) + 1e-6

    # 회전 불변 3D 거리 비율 + 무릎·뒤꿈치 높이 단차
    ankle_dist = np.linalg.norm(low_seq[:, 27] - low_seq[:, 28], axis=-1) / thigh_len
    knee_dist = np.linalg.norm(low_seq[:, 25] - low_seq[:, 26], axis=-1) / thigh_len
    knee_y_diff = np.abs(low_seq[:, 25, 1] - low_seq[:, 26, 1]) / thigh_len
    heel_y_diff = np.abs(low_seq[:, 29, 1] - low_seq[:, 30, 1]) / thigh_len

    spread_score = float(np.median(ankle_dist + 0.5 * knee_dist + 1.5 * (knee_y_diff + heel_y_diff)))
    return deepest_knee_deg, pelvis_drop_m, spread_score


def fit_lower_body_bounds():
    """학습 데이터(data/processed)에서 OOD 하한선 및 스쿼트/런지 3D 보폭 기준 자동 산출"""
    bounds = {}
    score_map = {}

    for cls_name in ["lunge", "squat"]:
        cls_dir = PROC_TRAIN_DIR / cls_name
        knees, drops, scores = [], [], []
        if cls_dir.exists():
            for npy_path in sorted(cls_dir.glob("*.npy")):
                seq = np.load(npy_path)
                k_deg, p_drop, sp_score = extract_lower_body_kinematics(seq)
                knees.append(k_deg)
                drops.append(p_drop)
                scores.append(sp_score)

        knee_margin = 12.0 if cls_name == "lunge" else 8.0
        drop_scale = 0.60 if cls_name == "lunge" else 0.70

        if knees:
            bounds[cls_name] = {
                "max_knee_deg": float(np.percentile(knees, 95) + knee_margin),
                "min_pelvis_drop": float(np.percentile(drops, 5) * drop_scale),
            }
            score_map[cls_name] = float(np.median(scores))
        else:
            bounds[cls_name] = {"max_knee_deg": 135.0, "min_pelvis_drop": 0.12}
            score_map[cls_name] = 1.4 if cls_name == "squat" else 2.8

    # 스쿼트(작음) vs 런지(큼) 3D 보폭 분기 기준점 (중점 ± 10% 중립 구간)
    s_med = score_map["squat"]
    l_med = score_map["lunge"]
    mid = 0.5 * (s_med + l_med)
    margin = 0.10 * abs(l_med - s_med)

    bounds["_squat_lunge_split"] = {
        "squat_med": s_med,
        "lunge_med": l_med,
        "mid": mid,
        "squat_max": mid - margin,
        "lunge_min": mid + margin,
    }
    return bounds


def load_test_clips(valid_labels):
    clips = []
    for cls_dir in sorted(TEST_DIR.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name not in valid_labels:
            continue
        true_label = cls_dir.name
        for npy_path in sorted(cls_dir.glob("*.npy")):
            seq = np.load(npy_path)
            clips.append((true_label, npy_path.name, seq, make_windows(seq, SEQ_LENGTH, STRIDE)))
    return clips


def evaluate_model(model, clips, class_names, device, lower_bounds=None):
    model.eval()
    rows = []
    with torch.no_grad():
        for true_label, fname, seq, wins in clips:
            x = torch.tensor(wins, dtype=torch.float32, device=device)
            probs = F.softmax(model(x), dim=-1).cpu().numpy()
            win_conf = probs.max(axis=1)

            k = max(1, int(np.ceil(len(probs) * 0.5)))
            top_idx = np.argsort(win_conf)[-k:]
            agg_prob = probs[top_idx].mean(axis=0)

            pred_id = int(agg_prob.argmax())
            max_conf = float(agg_prob[pred_id])
            top_cls = class_names[pred_id]

            knee_deg, pelvis_drop, spread_score = extract_lower_body_kinematics(seq)
            gate_note = "pass"

            if max_conf < CONF_THRESH:
                pred_label = "unknown"
                gate_note = "low_conf"
            elif lower_bounds is not None and top_cls in ("lunge", "squat"):
                b = lower_bounds[top_cls]
                # 1차 게이트: 무릎 굴곡 부족 또는 골반 수직 하강 부족 시 unknown 거절
                if (knee_deg > b["max_knee_deg"]) or (pelvis_drop < b["min_pelvis_drop"]):
                    pred_label = "unknown"
                    gate_note = "ood_reject"
                else:
                    # 2차 게이트: 회전 불변 3D 보폭 점수 기반 squat/lunge 분기 보정
                    sp = lower_bounds["_squat_lunge_split"]
                    if top_cls == "lunge" and spread_score <= sp["squat_max"]:
                        pred_label = "squat"
                        gate_note = "lunge->squat"
                    elif top_cls == "squat" and spread_score >= sp["lunge_min"]:
                        pred_label = "lunge"
                        gate_note = "squat->lunge"
                    else:
                        pred_label = top_cls
            else:
                pred_label = top_cls

            rows.append({
                "file": fname,
                "true_label": true_label,
                "pred_label": pred_label,
                "top_known_class": top_cls,
                "max_conf": round(max_conf, 4),
                "min_knee_deg": round(knee_deg, 1),
                "pelvis_drop_m": round(pelvis_drop, 3),
                "spread_score": round(spread_score, 3),
                "gate_note": gate_note,
            })
    return rows


def calc_metrics(rows):
    tot = np.mean([r["true_label"] == r["pred_label"] for r in rows]) * 100
    knw = [r for r in rows if r["true_label"] != "unknown"]
    unk = [r for r in rows if r["true_label"] == "unknown"]
    k_acc = np.mean([r["true_label"] == r["pred_label"] for r in knw]) * 100 if knw else 0.0
    u_acc = np.mean([r["pred_label"] == "unknown" for r in unk]) * 100 if unk else 0.0
    return tot, k_acc, u_acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    all_names = class_names + ["unknown"]
    clips = load_test_clips(set(all_names))

    # 1. Before (C5_Vel_Feature)
    with open(RES_DIR / "best_cnn_config.json", "r", encoding="utf-8") as f:
        b_cfg = json.load(f)
    before_model = ConfigurableCNN1D(
        in_features=99,
        num_classes=len(class_names),
        channels=tuple(b_cfg.get("channels", [64, 32])),
        kernels=tuple(b_cfg.get("kernels", [7, 5])),
        dropout=b_cfg.get("dropout", 0.4),
        pool=b_cfg.get("pool", "avg"),
        use_velocity=b_cfg.get("use_velocity", True),
    ).to(device)
    before_model.load_state_dict(
        torch.load(CKPT_DIR / "final_cnn1d.pth", map_location=device, weights_only=True)
    )
    before_rows = evaluate_model(before_model, clips, class_names, device, lower_bounds=None)

    # 2. After (PostExamCNN1D v4 + Kinematic Gate)
    with open(RES_DIR / "postexam_cnn_config.json", "r", encoding="utf-8") as f:
        a_cfg = json.load(f)
    after_model = PostExamCNN1D(
        in_features=99,
        num_classes=len(class_names),
        channels=tuple(a_cfg.get("channels", [64, 32])),
        kernels=tuple(a_cfg.get("kernels", [7, 5])),
        dropout=a_cfg.get("dropout", 0.4),
        arm_lat_weight=a_cfg.get("arm_lat_weight", 1.3),
        use_arm_lateral=a_cfg.get("use_arm_lateral", True),
        use_class_intrinsic=a_cfg.get("use_class_intrinsic", True),
    ).to(device)
    after_model.load_state_dict(
        torch.load(CKPT_DIR / "final_cnn1d_postexam.pth", map_location=device, weights_only=True)
    )

    lower_bounds = fit_lower_body_bounds()
    sp = lower_bounds["_squat_lunge_split"]
    print("\n=== [학습셋 기반 Kinematic Gate 기준점] ===")
    for k in ("lunge", "squat"):
        v = lower_bounds[k]
        print(f"  {k:<6} | 허용 최대 무릎각도 <= {v['max_knee_deg']:5.1f}° | 최소 골반하강 >= {v['min_pelvis_drop']:.3f}m")
    print(
        f"  3D 보폭 | Train squat 중앙값={sp['squat_med']:.3f} vs lunge 중앙값={sp['lunge_med']:.3f} "
        f"| squat 보정 <= {sp['squat_max']:.3f}, lunge 보정 >= {sp['lunge_min']:.3f}"
    )

    after_rows = evaluate_model(after_model, clips, class_names, device, lower_bounds=lower_bounds)

    csv_path = RES_DIR / "05_test_predictions_after.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(after_rows[0].keys()))
        writer.writeheader()
        writer.writerows(after_rows)

    b_tot, b_knw, b_unk = calc_metrics(before_rows)
    a_tot, a_knw, a_unk = calc_metrics(after_rows)

    print(f"\n=== Open-Set Test Evaluation (Total Clips: {len(clips)}) ===")
    print(f"Before (C5_Vel_Feature)          : Total={b_tot:.1f}% | Known={b_knw:.1f}% | Unk={b_unk:.1f}%")
    print(f"After  (PostExam + Kin. Gate)    : Total={a_tot:.1f}% | Known={a_knw:.1f}% | Unk={a_unk:.1f}%")

    print("\n[lunge / squat / unknown 클립별 물리 지표 및 게이트 결과]")
    for r in after_rows:
        if r["true_label"] in ("lunge", "squat", "unknown"):
            print(
                f"  - {r['file']:<18} | 정답={r['true_label']:<8} | CNN후보={r['top_known_class']:<12} "
                f"| 무릎={r['min_knee_deg']:5.1f}° | 골반={r['pelvis_drop_m']:.3f}m "
                f"| 3D보폭={r['spread_score']:.3f} ({r['gate_note']}) -> {r['pred_label']}"
            )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, rows, title in [
        (axes[0], before_rows, f"Before (C5_Vel_Feature)\nTotal={b_tot:.1f}% | Known={b_knw:.1f}% | Unk={b_unk:.1f}%"),
        (axes[1], after_rows, f"After (PostExamCNN1D + Kinematic Gate)\nTotal={a_tot:.1f}% | Known={a_knw:.1f}% | Unk={a_unk:.1f}%"),
    ]:
        cm = confusion_matrix([r["true_label"] for r in rows], [r["pred_label"] for r in rows], labels=all_names)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(all_names)))
        ax.set_yticks(range(len(all_names)))
        ax.set_xticklabels(all_names, rotation=25, ha="right")
        ax.set_yticklabels(all_names)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        for i in range(len(all_names)):
            for j in range(len(all_names)):
                val = cm[i, j]
                color = "white" if val > cm.max() * 0.5 else "#003049"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10)

    plt.tight_layout()
    out_img = GRAPH_DIR / "05_openset_cm_before_vs_after.png"
    plt.savefig(out_img, dpi=180)
    print(f"\nSaved -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()