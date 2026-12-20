from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
IN_ROOT = ROOT / "data" / "raw_keypoints"
OUT_ROOT = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"
GRAPH_DIR = RESULT_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = RESULT_DIR / "best_postprocess_config.json"
SKIP_EXISTING = False  # 설정 확정 후 전체 덮어쓰기 (추가분만 처리 시 True)

BONE_CHAINS = [
    (23, 25, [25, 27, 29, 31]), (24, 26, [26, 28, 30, 32]),
    (25, 27, [27, 29, 31]),     (26, 28, [28, 30, 32]),
    (11, 13, [13, 15, 17, 19, 21]), (12, 14, [14, 16, 18, 20, 22]),
    (13, 15, [15, 17, 19, 21]),     (14, 16, [16, 18, 20, 22]),
]


def load_best_postprocess_cfg():
    default_cfg = {"mode": "enhanced", "vis_thresh": 0.3, "win_len": 15, "poly": 3, "bone_norm": True, "ground": "smooth", "ground_win": 25}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = dict(data["params"])
        cfg["vis_thresh"] = min(cfg.get("vis_thresh", 0.5), 0.3)  # 긴 구간 일직선화 방지
        print(f"[Config Loaded] {data.get('selected_method')} -> {cfg}")
        return cfg, data.get("selected_method", "Custom")
    return default_cfg, "Default_P5_SG15"


def load_npz(npz_path: Path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    if len(data) == 0:
        return np.empty((0, 33, 3), dtype=np.float64), np.empty((0, 33), dtype=np.float64)
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    pts_seq, vis_seq = [], []
    for _, grp in df.groupby("frame"):
        if len(grp) != 33:
            continue
        grp = grp.sort_values("landmark")
        pts_seq.append(grp[["x", "y", "z"]].values)
        vis_seq.append(grp["visibility"].values)
    return np.asarray(pts_seq, dtype=np.float64), np.asarray(vis_seq, dtype=np.float64)


def postprocess_motion(raw_seq: np.ndarray, vis_seq: np.ndarray, cfg: dict, max_interp_gap: int = 10) -> np.ndarray:
    T, J, C = raw_seq.shape
    seq = raw_seq.copy()

    # 1) 짧은 저신뢰도 구간만 제한 선형 보간 (긴 구간 일직선 왜곡 방지)
    vis_thresh = cfg.get("vis_thresh", 0.3)
    for j in range(J):
        low_vis = vis_seq[:, j] < vis_thresh
        if np.any(low_vis) and not np.all(low_vis):
            for c in range(C):
                s = pd.Series(seq[:, j, c])
                s[low_vis] = np.nan
                interp = s.interpolate(method="linear", limit=max_interp_gap, limit_area="inside")
                seq[:, j, c] = interp.fillna(pd.Series(raw_seq[:, j, c])).values

    # 2) Savitzky-Golay 3D 스무딩
    win_len = cfg.get("win_len", 15)
    if win_len >= 5 and T >= 5:
        w = min(win_len, T if T % 2 == 1 else T - 1)
        if w >= 5:
            seq = savgol_filter(seq, window_length=w, polyorder=min(cfg.get("poly", 3), w - 1), axis=0)

    # 3) 주요 사지 뼈 길이 중앙값 정규화
    if cfg.get("bone_norm", True):
        for p_idx, c_idx, descendants in BONE_CHAINS:
            vecs = seq[:, c_idx] - seq[:, p_idx]
            lengths = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-8
            target_len = float(np.median(lengths))
            delta = (vecs / lengths) * target_len - vecs
            for d in descendants:
                seq[:, d] += delta

    # 4) 평활화된 지면 보정 (전신 동시 보정)
    if cfg.get("ground", "smooth") == "smooth":
        foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
        g_win = cfg.get("ground_win", 25)
        wg = min(g_win, T if T % 2 == 1 else T - 1)
        smooth_ground = savgol_filter(foot_y, window_length=wg, polyorder=min(2, wg - 1)) if wg >= 5 else foot_y
        seq[:, :, 1] -= smooth_ground[:, None]
        min_y = seq[:, :, 1].min(axis=1)
        seq[:, :, 1] -= np.minimum(min_y, 0.0)[:, None]

    return seq.astype(np.float32)


def main():
    cfg, method_name = load_best_postprocess_cfg()
    if not IN_ROOT.exists():
        raise FileNotFoundError(f"입력 폴더 없음: {IN_ROOT}")

    raw_jerks, proc_jerks = [], []
    raw_bone_stds, proc_bone_stds = [], []
    sample_pair = None

    print(f"\n=== [Step 2-1] Train Post-Processing ({method_name}) ===")
    for class_dir in sorted(p for p in IN_ROOT.iterdir() if p.is_dir()):
        for npz_path in sorted(class_dir.glob("*.npz")):
            out_npy = OUT_ROOT / class_dir.name / f"{npz_path.stem}.npy"
            raw_seq, vis_seq = load_npz(npz_path)
            if len(raw_seq) < 10:
                print(f"  [Skip - too short] {npz_path.name} ({len(raw_seq)}f)")
                continue

            if SKIP_EXISTING and out_npy.exists():
                proc_seq = np.load(out_npy)
                tag = "Skip"
            else:
                proc_seq = postprocess_motion(raw_seq, vis_seq, cfg)
                out_npy.parent.mkdir(parents=True, exist_ok=True)
                np.save(out_npy, proc_seq)
                tag = "Done"

            raw_jerks.append(float(np.linalg.norm(np.diff(raw_seq, n=3, axis=0), axis=-1).mean()))
            proc_jerks.append(float(np.linalg.norm(np.diff(proc_seq, n=3, axis=0), axis=-1).mean()))
            raw_bone_stds.append(float(np.linalg.norm(raw_seq[:, 23] - raw_seq[:, 25], axis=-1).std()))
            proc_bone_stds.append(float(np.linalg.norm(proc_seq[:, 23] - proc_seq[:, 25], axis=-1).std()))

            if sample_pair is None:
                sample_pair = (npz_path.stem, raw_seq, proc_seq)
            print(f"  [{tag}] {out_npy.relative_to(ROOT)} | Frames: {len(proc_seq)}")

    if sample_pair is None:
        print("전처리할 학습 .npz 파일이 없습니다.")
        return

    name, r_seq, p_seq = sample_pair
    N = min(200, len(r_seq))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    fig.suptitle(f"Step 2-1: Train Raw vs Post-Processed ({method_name}, sample={name})", fontweight="bold")

    axes[0].plot(r_seq[:N, 25, 1], label="Step 1: Raw", color="#8d99ae", alpha=0.75, linestyle="--")
    axes[0].plot(p_seq[:N, 25, 1], label=f"Step 2: {method_name}", color="#0077b6", linewidth=2)
    axes[0].set_title("Left Knee Y Trajectory (Motion Preserved)")
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Height (m)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].bar(["Step 1 (Raw)", "Step 2 (Proc)"], [np.mean(raw_jerks), np.mean(proc_jerks)], color=["#8d99ae", "#0077b6"])
    axes[1].set_title("Avg Mean Jerk Across All Train Videos")
    axes[1].set_ylabel("Jerk (Lower = Better)")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(["Step 1 (Raw)", "Step 2 (Proc)"], [np.mean(raw_bone_stds), np.mean(proc_bone_stds)], color=["#8d99ae", "#2a9d8f"])
    axes[2].set_title("Avg Thigh Bone Std Across All Train Videos")
    axes[2].set_ylabel("Std (m, Lower = Better)")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_img = GRAPH_DIR / "02_1_train_raw_vs_processed.png"
    plt.savefig(out_img, dpi=180)
    print(f"\nSaved Step 2-1 graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()