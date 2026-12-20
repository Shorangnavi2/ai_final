from pathlib import Path
import json
import numpy as np
from scipy.signal import savgol_filter, find_peaks


def _pelvis_relative_flat(motion: np.ndarray) -> np.ndarray:
    """카메라 위치 차이를 제거하기 위해 골반 중점을 원점으로 맞춘 뒤 (T, 99)로 변환"""
    pelvis = 0.5 * (motion[:, 23:24, :] + motion[:, 24:25, :])
    return (motion - pelvis).reshape(len(motion), -1)


def _smooth_1d(sig: np.ndarray, win: int = 11) -> np.ndarray:
    w = min(win, len(sig) if len(sig) % 2 == 1 else len(sig) - 1)
    if w >= 5:
        return savgol_filter(sig, window_length=w, polyorder=3)
    return sig


def fit_rep_profiles(processed_dir: Path, out_json: Path, min_rep_frames: int = 18):
    """
    [학습 데이터 기반] 각 운동 클래스의 주 움직임 축(SVD 1st PC)과
    1회 반복 진폭 기준(prominence)을 학습해 JSON으로 저장
    """
    profiles = {}
    for class_dir in sorted(p for p in processed_dir.iterdir() if p.is_dir()):
        npy_files = sorted(class_dir.glob("*.npy"))
        if not npy_files:
            continue

        rel_list = [_pelvis_relative_flat(np.load(p)) for p in npy_files]
        all_frames = np.concatenate(rel_list, axis=0)

        mean_vec = all_frames.mean(axis=0)
        _, _, vt = np.linalg.svd(all_frames - mean_vec, full_matrices=False)
        axis = vt[0]

        amps = []
        for rel in rel_list:
            sig = _smooth_1d((rel - mean_vec) @ axis)
            amps.append(float(np.percentile(sig, 95) - np.percentile(sig, 5)))
        median_amp = float(np.median(amps))

        profiles[class_dir.name] = {
            "mean": mean_vec.tolist(),
            "axis": axis.tolist(),
            "prominence": max(0.05, median_amp * 0.35),  # 학습 진폭의 35% 이상 왕복 시 1회 인정
            "min_distance": int(min_rep_frames),         # 30 FPS 기준 최소 0.6초 간격
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2, ensure_ascii=False)
    print(f"[Rep Profiles Learned] Saved -> {out_json.name} ({list(profiles.keys())})")
    return profiles


def count_action_reps(motion: np.ndarray, action_label: str, profiles: dict, active_mask: np.ndarray = None):
    """
    [테스트 추론용] 예측된 운동의 학습 주축에 테스트 모션을 투영하여
    활성 구간 내부의 완전한 1주기 반복 횟수(Peak)를 카운팅
    """
    if action_label not in profiles:
        return 0, np.zeros(len(motion)), [], 0.0

    prof = profiles[action_label]
    mean_vec = np.asarray(prof["mean"], dtype=np.float32)
    axis = np.asarray(prof["axis"], dtype=np.float32)
    prominence = float(prof["prominence"])
    min_dist = int(prof["min_distance"])

    rel = _pelvis_relative_flat(motion)
    sig = _smooth_1d((rel - mean_vec) @ axis)

    peaks, _ = find_peaks(sig, prominence=prominence, distance=min_dist)
    if active_mask is not None:
        peaks = np.array([p for p in peaks if active_mask[p]], dtype=int)

    return int(len(peaks)), sig, peaks.tolist(), prominence