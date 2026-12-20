from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
RESULT_DIR = ROOT / "results"
GRAPH_DIR = RESULT_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

BONE_CHAINS = [
    (23, 25, [25, 27, 29, 31]), (24, 26, [26, 28, 30, 32]),
    (25, 27, [27, 29, 31]),     (26, 28, [28, 30, 32]),
    (11, 13, [13, 15, 17, 19, 21]), (12, 14, [14, 16, 18, 20, 22]),
    (13, 15, [15, 17, 19, 21]),     (14, 16, [16, 18, 20, 22]),
]

# 비교할 전처리 조건 6종
POSTPROCESS_CANDIDATES = {
    "P0_Raw":           {"mode": "raw",      "vis_thresh": 0.5, "win_len": 0,  "poly": 3, "bone_norm": False, "ground": "none",   "ground_win": 21},
    "P1_Basic_Ground":  {"mode": "basic",    "vis_thresh": 0.5, "win_len": 0,  "poly": 3, "bone_norm": False, "ground": "basic",  "ground_win": 0},
    "P2_Bonus_SG11":    {"mode": "enhanced", "vis_thresh": 0.5, "win_len": 11, "poly": 3, "bone_norm": False, "ground": "smooth", "ground_win": 21},
    "P3_Adv_SG7":       {"mode": "enhanced", "vis_thresh": 0.5, "win_len": 7,  "poly": 3, "bone_norm": True,  "ground": "smooth", "ground_win": 15},
    "P4_Adv_SG11":      {"mode": "enhanced", "vis_thresh": 0.5, "win_len": 11, "poly": 3, "bone_norm": True,  "ground": "smooth", "ground_win": 21},
    "P5_Adv_SG15":      {"mode": "enhanced", "vis_thresh": 0.5, "win_len": 15, "poly": 3, "bone_norm": True,  "ground": "smooth", "ground_win": 25},
}


def find_first_lunge_npz() -> Path:
    """data/raw_keypoints/lunge/에서 첫 번째 .npz 파일 자동 탐색"""
    lunge_dir = RAW_KEYPOINT_DIR / "lunge"
    if lunge_dir.exists():
        files = sorted(lunge_dir.glob("*.npz"))
        if files:
            return files[0]
    # lunge 폴더명이 다를 경우 첫 번째 클래스 폴더의 첫 .npz 사용
    all_npz = sorted(RAW_KEYPOINT_DIR.rglob("*.npz"))
    if all_npz:
        return all_npz[0]
    raise FileNotFoundError(f"{RAW_KEYPOINT_DIR} 아래에 추출된 .npz 파일이 없습니다. 1단계를 먼저 실행하세요.")


def load_npz(npz_path: Path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    pts_seq, vis_seq = [], []
    for _, grp in df.groupby("frame"):
        grp = grp.sort_values("landmark")
        pts_seq.append(grp[["x", "y", "z"]].values)
        vis_seq.append(grp["visibility"].values)
    return np.asarray(pts_seq, dtype=np.float64), np.asarray(vis_seq, dtype=np.float64)


def apply_postprocess(raw_seq: np.ndarray, vis_seq: np.ndarray, cfg: dict) -> np.ndarray:
    T, J, C = raw_seq.shape
    seq = raw_seq.copy()

    if cfg["mode"] == "raw":
        return seq

    if cfg["mode"] == "basic":
        foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
        seq[:, :, 1] -= foot_y[:, None]
        seq[:, :, 1] = np.maximum(seq[:, :, 1], 0.0)
        return seq

    # 1) 저신뢰도 선형 보간
    vis_thresh = cfg["vis_thresh"]
    for j in range(J):
        low_vis = vis_seq[:, j] < vis_thresh
        if np.any(low_vis) and not np.all(low_vis):
            for c in range(C):
                s = pd.Series(seq[:, j, c])
                s[low_vis] = np.nan
                seq[:, j, c] = s.interpolate(method="linear", limit_direction="both").values

    # 2) Savitzky-Golay 3D 스무딩
    win_len = cfg["win_len"]
    if win_len >= 5:
        w = min(win_len, T if T % 2 == 1 else T - 1)
        if w >= 5:
            seq = savgol_filter(seq, window_length=w, polyorder=min(cfg["poly"], w - 1), axis=0)

    # 3) 주요 사지 뼈 길이 중앙값 정규화
    if cfg["bone_norm"]:
        for p_idx, c_idx, descendants in BONE_CHAINS:
            vecs = seq[:, c_idx] - seq[:, p_idx]
            lengths = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-8
            target_len = float(np.median(lengths))
            delta = (vecs / lengths) * target_len - vecs
            for d in descendants:
                seq[:, d] += delta

    # 4) 평활화된 지면 보정 (전신 동시 보정)
    if cfg["ground"] == "smooth":
        foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
        g_win = cfg["ground_win"]
        wg = min(g_win, T if T % 2 == 1 else T - 1)
        smooth_ground = savgol_filter(foot_y, window_length=wg, polyorder=min(2, wg - 1)) if wg >= 5 else foot_y
        seq[:, :, 1] -= smooth_ground[:, None]
        min_y = seq[:, :, 1].min(axis=1)
        seq[:, :, 1] -= np.minimum(min_y, 0.0)[:, None]

    return seq


def evaluate_sequence(seq: np.ndarray, ref_raw: np.ndarray) -> dict:
    jerk_mag = np.linalg.norm(np.diff(seq, n=3, axis=0), axis=-1)
    mean_jerk = float(jerk_mag.mean())
    p99_jerk = float(np.percentile(jerk_mag, 99))

    thigh_std = float(np.linalg.norm(seq[:, 23] - seq[:, 25], axis=-1).std())
    shin_std = float(np.linalg.norm(seq[:, 25] - seq[:, 27], axis=-1).std())
    arm_std = float(np.linalg.norm(seq[:, 11] - seq[:, 13], axis=-1).std())
    bone_std = (thigh_std + shin_std + arm_std) / 3.0

    min_foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    ground_mae = float(np.abs(min_foot_y).mean())

    # 골반 중심 상대 좌표 기준 동작 보존율 (상관계수 r)
    p_seq = 0.5 * (seq[:, 23:24, :] + seq[:, 24:25, :])
    p_ref = 0.5 * (ref_raw[:, 23:24, :] + ref_raw[:, 24:25, :])
    fidelity_r = float(np.corrcoef((seq - p_seq).flatten(), (ref_raw - p_ref).flatten())[0, 1])

    return {
        "mean_jerk": mean_jerk,
        "p99_jerk": p99_jerk,
        "bone_std": bone_std,
        "ground_mae": ground_mae,
        "fidelity_r": fidelity_r,
    }


def compute_scores(df: pd.DataFrame) -> pd.Series:
    def norm_lower_better(s):
        if s.max() == s.min():
            return pd.Series([1.0] * len(s), index=s.index)
        return 1.0 - (s - s.min()) / (s.max() - s.min() + 1e-8)

    jerk_s = norm_lower_better(df["mean_jerk"])
    spike_s = norm_lower_better(df["p99_jerk"])
    bone_s = norm_lower_better(df["bone_std"])
    ground_s = norm_lower_better(df["ground_mae"])
    # 동작 보존율(r): 0.85~1.0 구간을 0~1로 민감하게 반영해 과스무딩에 페널티 부여
    fid_s = ((df["fidelity_r"] - 0.85) / 0.15).clip(0.0, 1.0)

    total = (0.25 * jerk_s + 0.20 * spike_s + 0.20 * bone_s + 0.15 * ground_s + 0.20 * fid_s) * 100.0
    return total.round(2)


def main():
    npz_path = find_first_lunge_npz()
    raw_seq, vis_seq = load_npz(npz_path)
    print(f"=== Step 2-0: 전처리 조건 비교 (기준 파일: {npz_path.relative_to(ROOT)}, Frames={len(raw_seq)}) ===\n")

    records = []
    seqs = {}
    for name, cfg in POSTPROCESS_CANDIDATES.items():
        proc = apply_postprocess(raw_seq, vis_seq, cfg)
        seqs[name] = proc
        m = evaluate_sequence(proc, ref_raw=raw_seq)
        m["method"] = name
        records.append(m)
        print(
            f"[{name:16s}] Jerk: {m['mean_jerk']:.5f} | 99%Spike: {m['p99_jerk']:.4f} | "
            f"BoneStd: {m['bone_std']:.5f} | GroundMAE: {m['ground_mae']:.4f} | Fidelity(r): {m['fidelity_r']:.4f}"
        )

    df = pd.DataFrame(records).set_index("method")
    df["suitability_score"] = compute_scores(df)
    df_sorted = df.sort_values("suitability_score", ascending=False)

    # P0_Raw 제외 후처리 방식 중 최고점 선정
    best_name = next(idx for idx in df_sorted.index if idx != "P0_Raw")

    print("\n=== Step 2-0: 전처리 방식별 종합 순위 ===")
    print(df_sorted.round(5).to_string())
    print(f"\n>>> 최종 선정 전처리 설정: [{best_name}] (종합 점수 {df_sorted.loc[best_name, 'suitability_score']:.2f} / 100)")

    # 1) 비교 CSV & 확정 설정 JSON 저장
    csv_path = RESULT_DIR / "02_0_postprocess_comparison.csv"
    df_sorted.to_csv(csv_path, encoding="utf-8-sig")

    cfg_out = {
        "selected_method": best_name,
        "reference_npz": str(npz_path.relative_to(ROOT)),
        "params": POSTPROCESS_CANDIDATES[best_name],
        "metrics": {k: float(v) for k, v in df_sorted.loc[best_name].items()},
    }
    cfg_path = RESULT_DIR / "best_postprocess_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg_out, f, indent=2, ensure_ascii=False)
    print(f"Saved best postprocess config -> {cfg_path.relative_to(ROOT)}")

    # 2) 2x2 비교 그래프 저장
    names = df_sorted.index.tolist()
    colors = ["#0077b6" if n == best_name else ("#e63946" if n == "P0_Raw" else "#94a3b8") for n in names]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Step 2-0: Post-Processing Comparison on '{npz_path.name}' (Best: {best_name})", fontsize=13, fontweight="bold")

    # (1) 종합 점수
    bars = axes[0, 0].barh(names[::-1], df_sorted["suitability_score"][::-1], color=colors[::-1])
    axes[0, 0].set_xlim(0, 112)
    axes[0, 0].set_title("1. Overall Post-Processing Score (Higher = Better)")
    axes[0, 0].set_xlabel("Score (0 ~ 100)")
    axes[0, 0].grid(axis="x", alpha=0.3)
    for b in bars:
        axes[0, 0].text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}", va="center", fontweight="bold")

    # (2) Mean Jerk & Bone Std 비교
    x = np.arange(len(names))
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    b1 = ax2.bar(x - 0.18, df_sorted["mean_jerk"], width=0.35, label="Mean Jerk", color="#e76f51")
    b2 = ax2_r.bar(x + 0.18, df_sorted["bone_std"], width=0.35, label="Bone Length Std (m)", color="#264653")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.set_ylabel("Mean Jerk (Lower = Better)")
    ax2_r.set_ylabel("Bone Std (m, Lower = Better)")
    ax2.set_title("2. Smoothness (Jerk) vs Anatomical Stability (Bone Std)")
    ax2.legend(handles=[b1, b2], loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    # (3) 동작 보존율(Motion Fidelity r) vs 지면 오차(Ground MAE)
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    b3 = ax3.bar(x - 0.18, df_sorted["fidelity_r"], width=0.35, label="Motion Fidelity (r)", color="#2a9d8f")
    b4 = ax3_r.bar(x + 0.18, df_sorted["ground_mae"], width=0.35, label="Ground MAE (m)", color="#f4a261")
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, rotation=20, ha="right")
    ax3.set_ylim(0.8, 1.03)
    ax3.set_ylabel("Fidelity r (Higher = Better)")
    ax3_r.set_ylabel("Ground MAE (m, Lower = Better)")
    ax3.set_title("3. Motion Fidelity vs Ground Contact Error")
    ax3.legend(handles=[b3, b4], loc="upper right")
    ax3.grid(axis="y", alpha=0.3)

    # (4) Raw vs Basic vs Best 실제 왼쪽 무릎(25) Y 궤적 비교
    N = min(200, len(raw_seq))
    axes[1, 1].plot(seqs["P0_Raw"][:N, 25, 1], label="P0_Raw", color="#8d99ae", alpha=0.65, linestyle="--")
    axes[1, 1].plot(seqs["P1_Basic_Ground"][:N, 25, 1], label="P1_Basic_Ground", color="#f77f00", alpha=0.75)
    axes[1, 1].plot(seqs[best_name][:N, 25, 1], label=f"Best: {best_name}", color="#0077b6", linewidth=2.2)
    axes[1, 1].set_title("4. Left Knee Y Trajectory (Raw vs Basic vs Best)")
    axes[1, 1].set_xlabel("Frame")
    axes[1, 1].set_ylabel("Height (m)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_img = GRAPH_DIR / "02_0_postprocess_comparison.png"
    plt.savefig(out_img, dpi=180)
    print(f"Saved Step 2-0 comparison graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()