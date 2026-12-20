from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.action_models import PostExamCNN1D
from utils.rep_counter import fit_rep_profiles, count_action_reps

TEST_DIR = ROOT / "data" / "test_processed"
PROCESSED_DIR = ROOT / "data" / "processed"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
MODEL_PATH = ROOT / "checkpoints" / "final_cnn1d_postexam.pth"
CFG_PATH = ROOT / "results" / "postexam_cnn_config.json"
PROFILE_PATH = ROOT / "checkpoints" / "rep_profiles.json"

RESULT_DIR = ROOT / "results"
GRAPH_DIR = RESULT_DIR / "graphs"
REP_GRAPH_DIR = GRAPH_DIR / "step6_reps"
REP_GRAPH_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LENGTH = 30
STRIDE = 15
CONF_THRESH = 0.45


def save_individual_waveform(sig, active_mask, rep_frames, prom, pred_label, conf, reps, file_stem):
    """성공 파일 1개의 반복 횟수 파형 그래프를 PNG로 저장"""
    t = np.arange(len(sig))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(t, sig, color="#1d3557", linewidth=1.6, label="Motion Signal (Learned PC1)")
    ax.fill_between(
        t, sig.min(), sig.max(), where=active_mask,
        color="#a8dadc", alpha=0.35, label="Active Window"
    )
    if rep_frames:
        ax.scatter(rep_frames, sig[rep_frames], color="#e63946", s=60, zorder=5, label=f"Counted Reps ({reps})")
    ax.set_title(f"{file_stem} | {pred_label} ({conf*100:.1f}%) -> {reps} reps (Prom={prom:.2f})", fontweight="bold")
    ax.set_xlabel("Frame")
    ax.set_ylabel("PC1 Projection")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out_path = REP_GRAPH_DIR / f"06_rep_{file_stem}.png"
    plt.savefig(str(out_path), dpi=150)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        acfg = json.load(f)

    # 1) rep_profiles.json 로드 (없으면 학습 데이터로 자동 생성)
    if PROFILE_PATH.exists():
        with open(PROFILE_PATH, "r", encoding="utf-8") as f:
            profiles = json.load(f)
    else:
        profiles = fit_rep_profiles(PROCESSED_DIR, PROFILE_PATH)

    known_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    # 2) 최신 개선 모델(PostExamCNN1D) 로드
    model = PostExamCNN1D(
        in_features=99,
        num_classes=len(known_names),
        channels=tuple(acfg["channels"]),
        kernels=tuple(acfg["kernels"]),
        dropout=acfg["dropout"],
        arm_lat_weight=acfg["arm_lat_weight"],
        use_arm_lateral=acfg["use_arm_lateral"],
        use_class_intrinsic=acfg["use_class_intrinsic"],
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    # 3) 5종 테스트 파일 수집 (unknown 폴더 제외)
    test_files = []
    for cdir in sorted(d for d in TEST_DIR.iterdir() if d.is_dir()):
        cname = cdir.name.lower()
        if cname in labels:
            for p in sorted(cdir.glob("*.npy")):
                test_files.append((cname, p))

    if not test_files:
        raise RuntimeError(f"평가할 5종 테스트 .npy 파일이 없습니다: {TEST_DIR}")

    success_records = []
    skipped_records = []

    print(f"\n=== Step 6 [PostExamCNN1D]: Correctly Classified Test Files Rep Counting (Total Known Files: {len(test_files)}) ===")

    for true_label, npy_path in test_files:
        motion = np.load(npy_path)
        if len(motion) < SEQ_LENGTH:
            skipped_records.append((npy_path.name, true_label, "too_short", 0.0))
            continue

        starts = list(range(0, len(motion) - SEQ_LENGTH + 1, STRIDE))
        seqs = np.asarray([motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99) for s in starts], dtype=np.float32)

        with torch.no_grad():
            win_probs = torch.softmax(model(torch.from_numpy(seqs).to(device)), dim=1).cpu().numpy()

        # 상위 50% 활성 윈도우 평균 확률로 종목 판별
        top_k = max(1, int(np.ceil(len(win_probs) * 0.5)))
        active_idx = np.argsort(win_probs.max(axis=1))[-top_k:]
        agg_prob = win_probs[active_idx].mean(axis=0)

        top_id = int(np.argmax(agg_prob))
        top_conf = float(agg_prob[top_id])
        pred_label = "unknown" if top_conf < CONF_THRESH else known_names[top_id]

        # 예측에 성공한 파일만 횟수 카운팅 진행
        if pred_label != true_label:
            skipped_records.append((npy_path.name, true_label, pred_label, top_conf))
            continue

        active_mask = np.zeros(len(motion), dtype=bool)
        for idx, s in enumerate(starts):
            if win_probs[idx, top_id] >= CONF_THRESH:
                active_mask[s:s + SEQ_LENGTH] = True

        reps, sig, rep_frames, prom = count_action_reps(
            motion, pred_label, profiles, active_mask=active_mask
        )

        save_individual_waveform(
            sig, active_mask, rep_frames, prom, pred_label, top_conf, reps, npy_path.stem
        )

        success_records.append({
            "file": npy_path.name,
            "class": true_label,
            "confidence": round(top_conf, 4),
            "frames": len(motion),
            "counted_reps": reps,
            "rep_frames": str(rep_frames),
        })
        print(
            f"  [OK] {npy_path.name:<18} | 종목={true_label:<12} | 확신도={top_conf*100:5.1f}% "
            f"| 횟수={reps:2d}회 | 프레임={rep_frames}"
        )

    if skipped_records:
        print(f"\n[제외된 파일 ({len(skipped_records)}개) - 예측 실패 또는 Unknown]")
        for fname, t_lbl, p_lbl, conf in skipped_records:
            print(f"  [Skip] {fname:<18} | 실제={t_lbl:<10} -> 예측={p_lbl:<10} (확신도={conf*100:5.1f}%)")

    if not success_records:
        print("\n예측에 성공한 테스트 파일이 없습니다.")
        return

    # 4) 결과 CSV 저장
    df = pd.DataFrame(success_records)
    csv_path = RESULT_DIR / "06_test_rep_counts.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved Rep Count Table -> {csv_path.relative_to(ROOT)}")
    print(f"Saved Individual Waveforms -> {REP_GRAPH_DIR.relative_to(ROOT)}/ ({len(df)} files)")

    # 5) 전체 성공 파일 횟수 요약 막대그래프 출력
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.65), 4.8))
    labels_x = [f"{Path(f).stem}\n({c})" for f, c in zip(df["file"], df["class"])]
    bars = ax.bar(labels_x, df["counted_reps"], color="#0077b6")
    for bar, r in zip(bars, df["counted_reps"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f"{r}회", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Counted Reps")
    ax.set_title(f"Step 6 [PostExamCNN1D]: Rep Counting on Correctly Classified Test Files ({len(df)} files)", fontweight="bold")
    ax.set_ylim(0, max(df["counted_reps"].max() + 1.5, 3))
    plt.xticks(rotation=30, ha="right", fontsize=8.5)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    summary_img = GRAPH_DIR / "06_test_rep_summary_postexam.png"
    plt.savefig(str(summary_img), dpi=180, bbox_inches="tight")
    print(f"Saved Summary Chart -> {summary_img.relative_to(ROOT)}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()