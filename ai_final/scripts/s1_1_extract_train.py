from pathlib import Path
import json
import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
GRAPH_DIR = RESULT_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = RESULT_DIR / "best_extract_config.json"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

TRAIN_VIDEO_CANDIDATES = [
    ROOT / "data" / "videos_train",
    ROOT / "data" / "raw_videos_train",
    ROOT / "data" / "raw_videos",
]
OUT_ROOT = ROOT / "data" / "raw_keypoints"
SKIP_EXISTING = True  # 이미 추출된 .npz 파일은 건너뛰기 (전체 재추출 시 False)


def load_best_extract_params():
    default_params = {
        "model_complexity": 2,
        "smooth_landmarks": True,
        "min_detection_confidence": 0.3,
        "min_tracking_confidence": 0.3,
    }
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        print(f"[Config Loaded] {cfg.get('selected_setting')} -> {cfg['mediapipe_params']}")
        return cfg["mediapipe_params"], cfg.get("selected_setting", "Custom")
    return default_params, "Default_C5_0.3"


def extract_video_to_npz(video_path: Path, out_npz: Path, params: dict):
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    total_frames = 0
    detected_frames = 0

    with mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=params["model_complexity"],
        smooth_landmarks=params["smooth_landmarks"],
        min_detection_confidence=params["min_detection_confidence"],
        min_tracking_confidence=params["min_tracking_confidence"],
    ) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_world_landmarks:
                for lm_id, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append([detected_frames, lm_id, lm.x, -lm.y, lm.z, lm.visibility])
                detected_frames += 1
    cap.release()

    arr = np.asarray(rows, dtype=np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, data=arr)

    det_rate = (detected_frames / max(1, total_frames)) * 100.0
    low_vis_pct = float((arr[:, 5] < 0.5).mean() * 100.0) if len(arr) else 100.0
    return detected_frames, det_rate, low_vis_pct


def load_existing_stats(npz_path: Path):
    arr = np.load(npz_path, allow_pickle=True)["data"]
    frames = int(len(arr) // 33) if len(arr) else 0
    low_vis_pct = float((arr[:, 5] < 0.5).mean() * 100.0) if len(arr) else 100.0
    return frames, low_vis_pct


def main():
    params, setting_name = load_best_extract_params()
    vid_root = next((r for r in TRAIN_VIDEO_CANDIDATES if r.exists()), None)
    if vid_root is None:
        raise FileNotFoundError(f"학습 영상 폴더를 찾을 수 없습니다: {[str(r) for r in TRAIN_VIDEO_CANDIDATES]}")

    print(f"\n=== [Step 1-1] Train Keypoint Extraction ({vid_root.relative_to(ROOT)}) ===")
    stats = {}

    for class_dir in sorted(p for p in vid_root.iterdir() if p.is_dir()):
        videos = sorted(p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if not videos:
            continue
        stats.setdefault(class_dir.name, {"frames": [], "low_vis": []})

        for vid in videos:
            out_npz = OUT_ROOT / class_dir.name / f"{vid.stem}.npz"
            if SKIP_EXISTING and out_npz.exists():
                frames, low_vis = load_existing_stats(out_npz)
                print(f"  [Skip] {out_npz.relative_to(ROOT)} | Frames: {frames:3d} | LowVis: {low_vis:4.1f}%")
            else:
                frames, det_rate, low_vis = extract_video_to_npz(vid, out_npz, params)
                print(f"  [Done] {out_npz.relative_to(ROOT)} | Frames: {frames:3d} | Det: {det_rate:5.1f}% | LowVis: {low_vis:4.1f}%")
            stats[class_dir.name]["frames"].append(frames)
            stats[class_dir.name]["low_vis"].append(low_vis)

    if not stats:
        print("추출할 학습 영상이 없습니다.")
        return

    classes = list(stats.keys())
    avg_frames = [np.mean(stats[c]["frames"]) for c in classes]
    avg_low_vis = [np.mean(stats[c]["low_vis"]) for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(f"Step 1-1: Train Keypoints Quality ({setting_name})", fontweight="bold")

    axes[0].bar(classes, avg_frames, color="#0077b6")
    axes[0].axhline(30, color="#e63946", linestyle="--", label="Min Window (30f)")
    axes[0].set_title("Avg Extracted Frames per Train Video")
    axes[0].set_ylabel("Frames")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(classes, avg_low_vis, color="#e76f51")
    axes[1].set_title("Avg Low-Visibility Ratio (< 0.5)")
    axes[1].set_ylabel("Ratio (%)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_img = GRAPH_DIR / "01_1_extract_train_quality.png"
    plt.savefig(out_img, dpi=180)
    print(f"\nSaved Train extraction graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()