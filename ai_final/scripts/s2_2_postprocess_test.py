from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.s2_1_postprocess_train import load_best_postprocess_cfg, load_npz, postprocess_motion

IN_ROOT = ROOT / "data" / "test_keypoints"
OUT_ROOT = ROOT / "data" / "test_processed"
GRAPH_DIR = ROOT / "results" / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

SKIP_EXISTING = True  # 새로 추가한 테스트 파일만 처리 (전체 재처리 시 False)


def main():
    cfg, method_name = load_best_postprocess_cfg()
    if not IN_ROOT.exists():
        raise FileNotFoundError(f"테스트 키포인트 폴더 없음: {IN_ROOT}")

    raw_jerks, proc_jerks = [], []
    raw_bone_stds, proc_bone_stds = [], []
    sample_pair = None

    print(f"\n=== [Step 2-2] Test Post-Processing ({method_name}) ===")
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
        print("전처리할 테스트 .npz 파일이 없습니다.")
        return

    name, r_seq, p_seq = sample_pair
    N = min(200, len(r_seq))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    fig.suptitle(f"Step 2-2: Test Raw vs Post-Processed ({method_name}, sample={name})", fontweight="bold")

    axes[0].plot(r_seq[:N, 25, 1], label="Step 1: Raw", color="#8d99ae", alpha=0.75, linestyle="--")
    axes[0].plot(p_seq[:N, 25, 1], label=f"Step 2: {method_name}", color="#2a9d8f", linewidth=2)
    axes[0].set_title("Left Knee Y Trajectory (Test Sample)")
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Height (m)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].bar(["Step 1 (Raw)", "Step 2 (Proc)"], [np.mean(raw_jerks), np.mean(proc_jerks)], color=["#8d99ae", "#2a9d8f"])
    axes[1].set_title("Avg Mean Jerk Across All Test Videos")
    axes[1].set_ylabel("Jerk (Lower = Better)")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(["Step 1 (Raw)", "Step 2 (Proc)"], [np.mean(raw_bone_stds), np.mean(proc_bone_stds)], color=["#8d99ae", "#f4a261"])
    axes[2].set_title("Avg Thigh Bone Std Across All Test Videos")
    axes[2].set_ylabel("Std (m, Lower = Better)")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_img = GRAPH_DIR / "02_2_test_raw_vs_processed.png"
    plt.savefig(out_img, dpi=180)
    print(f"\nSaved Step 2-2 graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()