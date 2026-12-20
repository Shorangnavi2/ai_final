from pathlib import Path
from itertools import combinations
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "dataset"
GRAPH_DIR = ROOT / "results" / "graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2


def create_sequences(motion: np.ndarray):
    """(T, 33, 3) 모션 시퀀스를 (N, SEQ_LENGTH, 99) 슬라이딩 윈도우로 변환"""
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")
    if len(motion) < SEQ_LENGTH:
        return []
    return [
        motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
        for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)
    ]


def split_video_paths_balanced(video_items, val_ratio=VAL_RATIO):
    """
    길이 균형 영상 단위 분할 (Length-Stratified Video-level Split).
    영상 파일 단위로 분리하되, Val 시퀀스 비율이 val_ratio(20%)에 가장 가깝도록 조합 선택.
    """
    n = len(video_items)
    if n < 2:
        raise ValueError("각 클래스마다 최소 2개 이상의 유효한(.npy, 30프레임 이상) 영상 파일이 필요합니다.")

    n_val = min(max(1, round(n * val_ratio)), n - 1)
    counts = [len(seqs) for _, seqs in video_items]
    total_seqs = sum(counts)
    target_val_seqs = total_seqs * val_ratio
    mean_len = total_seqs / n

    if n <= 20:
        best_val_idx = None
        best_score = (float("inf"), float("inf"))
        for comb in combinations(range(n), n_val):
            val_sum = sum(counts[i] for i in comb)
            ratio_err = abs(val_sum - target_val_seqs)
            spread_err = sum(abs(counts[i] - mean_len) for i in comb)
            score = (ratio_err, spread_err)
            if score < best_score:
                best_score = score
                best_val_idx = set(comb)
    else:
        order = sorted(range(n), key=lambda i: counts[i])
        step = n / n_val
        best_val_idx = {order[int((k + 0.5) * step)] for k in range(n_val)}

    train_items = [video_items[i] for i in range(n) if i not in best_val_idx]
    val_items = [video_items[i] for i in range(n) if i in best_val_idx]
    return train_items, val_items


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"전처리 폴더가 없습니다: {INPUT_DIR} (2-1단계를 먼저 실행하세요.)")

    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    if not class_dirs:
        raise RuntimeError(f"클래스 폴더가 없습니다: {INPUT_DIR}")

    labels = {d.name: i for i, d in enumerate(class_dirs)}
    X_train, y_train, X_val, y_val = [], [], [], []
    vid_counts, tr_seq_counts, va_seq_counts = {}, {}, {}
    split_manifest = {}

    print(f"=== [Step 3] Length-Balanced Video-Level Split (SEQ={SEQ_LENGTH}, STRIDE={STRIDE}, VAL={VAL_RATIO}) ===")
    for class_dir in class_dirs:
        cname = class_dir.name
        label = labels[cname]
        paths = sorted(class_dir.glob("*.npy"))

        valid_items = []
        for p in paths:
            motion = np.load(p)
            seqs = create_sequences(motion)
            if not seqs:
                print(f"  [Skip - too short (<{SEQ_LENGTH}f)] {cname}/{p.name} ({len(motion)}f)")
                continue
            valid_items.append((p, seqs))

        train_items, val_items = split_video_paths_balanced(valid_items, val_ratio=VAL_RATIO)

        vid_counts[cname] = (len(train_items), len(val_items))
        tr_c = sum(len(seqs) for _, seqs in train_items)
        va_c = sum(len(seqs) for _, seqs in val_items)
        tr_seq_counts[cname], va_seq_counts[cname] = tr_c, va_c
        val_pct = (va_c / max(1, tr_c + va_c)) * 100.0

        split_manifest[cname] = {
            "train_videos": {p.name: len(seqs) for p, seqs in train_items},
            "val_videos": {p.name: len(seqs) for p, seqs in val_items},
            "train_seqs": tr_c,
            "val_seqs": va_c,
            "val_seq_ratio_pct": round(val_pct, 1),
        }

        for _, seqs in train_items:
            X_train.extend(seqs)
            y_train.extend([label] * len(seqs))
        for _, seqs in val_items:
            X_val.extend(seqs)
            y_val.extend([label] * len(seqs))

        print(
            f"  [{cname:14s}] Videos(Tr/Va): {len(train_items):2d}/{len(val_items):2d} | "
            f"Sequences(Tr/Va): {tr_c:4d}/{va_c:4d} (Val {val_pct:4.1f}%)"
        )

    if not X_train or not X_val:
        raise RuntimeError("유효한 Train 또는 Val 시퀀스가 생성되지 않았습니다.")

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2, ensure_ascii=False)

    print("\n=== Dataset Saved (Length-Balanced) ===")
    print(f"  X_train: {X_train.shape} | y_train: {y_train.shape}")
    print(f"  X_val  : {X_val.shape} | y_val  : {y_val.shape}")
    print(f"  Overall Val Ratio: {len(X_val) / (len(X_train) + len(X_val)) * 100:.1f}%")
    print(f"  Labels : {labels}")

    cnames = list(labels.keys())
    x = np.arange(len(cnames))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle("Step 3 (Improved): Length-Balanced Video-Level Split", fontweight="bold")

    b1 = axes[0].bar(x - 0.18, [vid_counts[c][0] for c in cnames], width=0.35, label="Train Videos", color="#1d3557")
    b2 = axes[0].bar(x + 0.18, [vid_counts[c][1] for c in cnames], width=0.35, label="Val Videos", color="#a8dadc")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cnames, rotation=20)
    axes[0].set_ylabel("Video Files")
    axes[0].set_title("Video Count per Class")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    b3 = axes[1].bar(x - 0.18, [tr_seq_counts[c] for c in cnames], width=0.35, label="Train Sequences", color="#0077b6")
    b4 = axes[1].bar(x + 0.18, [va_seq_counts[c] for c in cnames], width=0.35, label="Val Sequences", color="#f77f00")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cnames, rotation=20)
    axes[1].set_ylabel("Sequences (30f)")
    axes[1].set_title(f"Balanced Sequences (Total Tr={len(X_train)}, Va={len(X_val)})")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    for bars, ax in [(b1, axes[0]), (b2, axes[0]), (b3, axes[1]), (b4, axes[1])]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{int(h)}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out_img = GRAPH_DIR / "03_dataset_split_balanced.png"
    plt.savefig(out_img, dpi=180)
    print(f"Saved improved Step 3 graph -> {out_img.relative_to(ROOT)}")
    plt.show()


if __name__ == "__main__":
    main()