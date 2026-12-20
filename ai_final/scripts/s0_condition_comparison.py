from pathlib import Path
import json
import time
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
GRAPH_DIR = RESULT_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

# 학습 데이터 내 lunge 폴더 자동 탐색 후보 경로
LUNGE_DIR_CANDIDATES = [
    ROOT / "data" / "videos_train" / "lunge",
    ROOT / "data" / "raw_videos" / "lunge",
    ROOT / "data" / "raw_videos_train" / "lunge",
]

# 비교할 MediaPipe BlazePose 추출 설정 후보
SETTING_CANDIDATES = {
    "C0_Lite_sT_0.5":  {"model_complexity": 0, "smooth_landmarks": True,  "min_detection_confidence": 0.5, "min_tracking_confidence": 0.5},
    "C1_Full_sT_0.5":  {"model_complexity": 1, "smooth_landmarks": True,  "min_detection_confidence": 0.5, "min_tracking_confidence": 0.5},
    "C2_Heavy_sF_0.5": {"model_complexity": 2, "smooth_landmarks": False, "min_detection_confidence": 0.5, "min_tracking_confidence": 0.5},
    "C3_Heavy_sT_0.5": {"model_complexity": 2, "smooth_landmarks": True,  "min_detection_confidence": 0.5, "min_tracking_confidence": 0.5},
    "C4_Heavy_sT_0.7": {"model_complexity": 2, "smooth_landmarks": True,  "min_detection_confidence": 0.7, "min_tracking_confidence": 0.7},
    "C5_Heavy_sT_0.3": {"model_complexity": 2, "smooth_landmarks": True,  "min_detection_confidence": 0.3, "min_tracking_confidence": 0.3},
}


def find_first_lunge_video() -> Path:
    """학습 데이터의 lunge 폴더에서 첫 번째 영상 파일을 자동 탐색"""
    for cand_dir in LUNGE_DIR_CANDIDATES:
        if cand_dir.exists():
            videos = sorted(
                p for p in cand_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS
            )
            if videos:
                return videos[0]
    checked = "\n  - ".join(str(p) for p in LUNGE_DIR_CANDIDATES)
    raise FileNotFoundError(
        f"lunge 폴더에서 영상 파일을 찾지 못했습니다. 아래 경로 중 하나에 영상을 넣어주세요:\n  - {checked}"
    )


def extract_and_evaluate(video_path: Path, params: dict):
    """단일 설정으로 3D 키포인트를 추출하고 품질 지표를 계산"""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = 0
    detected_frames = 0
    pts_list, vis_list = [], []

    t0 = time.perf_counter()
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
                detected_frames += 1
                lms = res.pose_world_landmarks.landmark
                pts_list.append([[lm.x, -lm.y, lm.z] for lm in lms])
                vis_list.append([lm.visibility for lm in lms])
    elapsed = time.perf_counter() - t0
    cap.release()

    if detected_frames < 10:
        return {
            "total_frames": total_frames,
            "detected_frames": detected_frames,
            "detection_rate": 0.0,
            "mean_vis": 0.0,
            "low_vis_pct": 100.0,
            "mean_jerk": 1.0,
            "bone_std": 0.5,
            "fps": total_frames / max(elapsed, 1e-6),
        }, None

    seq = np.asarray(pts_list, dtype=np.float64)  # (T, 33, 3)
    vis = np.asarray(vis_list, dtype=np.float64)  # (T, 33)

    detection_rate = (detected_frames / max(1, total_frames)) * 100.0
    mean_vis = float(vis.mean())
    low_vis_pct = float((vis < 0.5).mean() * 100.0)
    mean_jerk = float(np.linalg.norm(np.diff(seq, n=3, axis=0), axis=-1).mean())

    # 런지 기준 주요 뼈 길이(허벅지·정강이·상완) 표준편차 평균
    thigh_std = float(np.linalg.norm(seq[:, 23] - seq[:, 25], axis=-1).std())
    shin_std = float(np.linalg.norm(seq[:, 25] - seq[:, 27], axis=-1).std())
    arm_std = float(np.linalg.norm(seq[:, 11] - seq[:, 13], axis=-1).std())
    bone_std = (thigh_std + shin_std + arm_std) / 3.0

    metrics = {
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "detection_rate": detection_rate,
        "mean_vis": mean_vis,
        "low_vis_pct": low_vis_pct,
        "mean_jerk": mean_jerk,
        "bone_std": bone_std,
        "fps": total_frames / max(elapsed, 1e-6),
    }
    return metrics, seq


def compute_suitability_scores(df: pd.DataFrame) -> pd.Series:
    """4개 핵심 지표를 0~100점 종합 적합도 점수로 환산"""
    def norm_lower_better(s):
        if s.max() == s.min():
            return pd.Series([1.0] * len(s), index=s.index)
        return 1.0 - (s - s.min()) / (s.max() - s.min() + 1e-8)

    det_score = df["detection_rate"] / 100.0
    vis_score = df["mean_vis"].clip(0.0, 1.0)
    jerk_score = norm_lower_better(df["mean_jerk"])
    bone_score = norm_lower_better(df["bone_std"])

    total = (0.30 * det_score + 0.30 * vis_score + 0.20 * jerk_score + 0.20 * bone_score) * 100.0
    return total.round(2)


def main():
    video_path = find_first_lunge_video()
    print(f"=== Step 0: 기준 영상 로드 완료 ===")
    print(f"Target Video: {video_path.relative_to(ROOT)}\n")

    records = []
    seqs_by_setting = {}

    for name, params in SETTING_CANDIDATES.items():
        metrics, seq = extract_and_evaluate(video_path, params)
        metrics["setting"] = name
        records.append(metrics)
        seqs_by_setting[name] = seq
        print(
            f"[{name:16s}] Det: {metrics['detection_rate']:5.1f}% "
            f"({metrics['detected_frames']}/{metrics['total_frames']}) | "
            f"Vis: {metrics['mean_vis']:.3f} | LowVis: {metrics['low_vis_pct']:4.1f}% | "
            f"Jerk: {metrics['mean_jerk']:.4f} | BoneStd: {metrics['bone_std']:.4f} | "
            f"FPS: {metrics['fps']:.1f}"
        )

    df = pd.DataFrame(records).set_index("setting")
    df["suitability_score"] = compute_suitability_scores(df)
    df = df.sort_values("suitability_score", ascending=False)

    best_name = df.index[0]
    worst_name = df.index[-1]

    print("\n=== Step 0: 설정별 키포인트 추출 품질 비교 (종합 점수 순) ===")
    cols = ["detection_rate", "mean_vis", "low_vis_pct", "mean_jerk", "bone_std", "fps", "suitability_score"]
    print(df[cols].round(4).to_string())
    print(f"\n>>> 최종 선정 설정: [{best_name}] (종합 적합도 {df.loc[best_name, 'suitability_score']:.2f} / 100)")
    print(f"    적용 파라미터: {SETTING_CANDIDATES[best_name]}")

    # 1) 비교 결과 CSV 저장
    csv_path = RESULT_DIR / "00_lunge_setting_comparison.csv"
    df.to_csv(csv_path, encoding="utf-8-sig")

    # 2) 다음 단계(1단계 전체 추출)에서 불러쓸 확정 설정 JSON 저장
    best_cfg = {
        "selected_setting": best_name,
        "reference_video": str(video_path.relative_to(ROOT)),
        "mediapipe_params": SETTING_CANDIDATES[best_name],
        "metrics": {k: float(v) for k, v in df.loc[best_name, cols].items()},
    }
    cfg_path = RESULT_DIR / "best_extract_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, indent=2, ensure_ascii=False)
    print(f"Saved best config -> {cfg_path.relative_to(ROOT)}")

    # 3) 비교 그래프 저장 (2x2)
    names = df.index.tolist()
    colors = ["#0077b6" if n == best_name else "#94a3b8" for n in names]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Step 0: Extraction Setting Comparison on '{video_path.name}' (Best: {best_name})",
        fontsize=13,
        fontweight="bold",
    )

    # (1) 종합 적합도 점수
    bars = axes[0, 0].barh(names[::-1], df["suitability_score"][::-1], color=colors[::-1])
    axes[0, 0].set_xlim(0, 112)
    axes[0, 0].set_title("1. Overall Suitability Score (Higher = Better)")
    axes[0, 0].set_xlabel("Score (0 ~ 100)")
    axes[0, 0].grid(axis="x", alpha=0.3)
    for b in bars:
        axes[0, 0].text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}", va="center", fontweight="bold")

    # (2) 검출률 vs 평균 신뢰도
    x = np.arange(len(names))
    axes[0, 1].bar(x - 0.18, df["detection_rate"], width=0.35, label="Detection Rate (%)", color="#1d3557")
    axes[0, 1].bar(x + 0.18, df["mean_vis"] * 100, width=0.35, label="Mean Visibility (%)", color="#2a9d8f")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(names, rotation=22, ha="right")
    axes[0, 1].set_ylim(0, 112)
    axes[0, 1].set_title("2. Detection Rate & Mean Visibility (Higher = Better)")
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", alpha=0.3)

    # (3) Mean Jerk(떨림) & Bone Std(3D 안정성)
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    b1 = ax3.bar(x - 0.18, df["mean_jerk"], width=0.35, label="Mean Jerk", color="#e76f51")
    b2 = ax3_r.bar(x + 0.18, df["bone_std"], width=0.35, label="Bone Length Std (m)", color="#264653")
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, rotation=22, ha="right")
    ax3.set_ylabel("Mean Jerk (Lower = Better)")
    ax3_r.set_ylabel("Bone Std (m, Lower = Better)")
    ax3.set_title("3. Noise (Jerk) & 3D Depth Stability (Bone Std)")
    ax3.legend(handles=[b1, b2], loc="upper right")
    ax3.grid(axis="y", alpha=0.3)

    # (4) 1위 설정 vs 최하위 설정 실제 왼쪽 무릎(25) Y 궤적 비교
    best_seq = seqs_by_setting[best_name]
    worst_seq = seqs_by_setting[worst_name]
    if best_seq is not None:
        N = min(200, len(best_seq))
        axes[1, 1].plot(best_seq[:N, 25, 1], label=f"Best: {best_name}", color="#0077b6", linewidth=2.0)
    if worst_seq is not None:
        Nw = min(200, len(worst_seq))
        axes[1, 1].plot(worst_seq[:Nw, 25, 1], label=f"Lowest: {worst_name}", color="#e63946", alpha=0.7, linestyle="--")
    axes[1, 1].set_title("4. Left Knee Y Trajectory (Best vs Lowest Setting)")
    axes[1, 1].set_xlabel("Frame")
    axes[1, 1].set_ylabel("Y Position (m)")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_img = GRAPH_DIR / "00_lunge_setting_comparison.png"
    plt.savefig(out_img, dpi=180)
    print(f"Saved Step 0 comparison graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()