# 3D Pose-based Bodyweight Exercise Classification & Rep Counting

단일 카메라 영상에서 MediaPipe BlazePose 3D 관절 시퀀스(`(30, 99)`)를 추출·후처리하여 **맨몸 근력 운동 5종(`lunge`, `pushup`, `russiantwist`, `situp`, `squat`)을 분류**하고, **미학습 동작(OOD: `unknown`)을 거절**하며 **학습 데이터 기반(SVD PC1) 반복 횟수(Rep)를 자동 카운팅**하는 프로젝트입니다.

- **Repository:** https://github.com/Shorangnavi2/ai_final
- **Author:** 박민규 (20203229)

---

## 1. Python Version & Installation

- **Python:** `3.10+` (테스트 환경: `Python 3.10.22`)
- **Install Command:**

```bash
pip install -r requirements.txt
```

---

## 2. Training & Re-run Pipeline

> **원본 영상 미포함 안내:** 개인정보 보호 및 GitHub 파일 용량 제한(25MB) 준수를 위해 원본 영상(`raw_videos/`, `raw_videos_test/`)과 데모 영상(`.mp4`)은 저장소에 포함하지 않았습니다. 저장소에 포함된 3D 키포인트 파일(`.npz`/`.npy`)을 사용하여 **Step 2(후처리)부터 전체 파이프라인을 에러 없이 재실행**할 수 있습니다.

### 2-1. 전체 학습 및 평가 재실행 순서 (Step 2 → Step 5)

1. **키포인트 후처리 (보간 · Savitzky-Golay 스무딩 · 뼈 길이 정규화 · 지면 보정)**
   ```bash
   python scripts/s2_1_postprocess_train.py
   python scripts/s2_2_postprocess_test.py
   ```
   *(※ 원본 영상을 직접 보유한 경우 `s1_1_extract_train.py`, `s1_2_extract_test.py`를 선행할 수 있습니다.)*

2. **영상 파일 단위 길이 균형 분할 (데이터 누수 차단, Train 8 : Val 2)**
   ```bash
   python scripts/s3_build_dataset.py
   ```

3. **모델 학습 (평가 전 기준선 Before & 평가 후 개선 모델 After)**
   ```bash
   python scripts/s4_1_cnn_condition_comparison.py    
   python scripts/s4_train_final_cnn.py      # Before: C5_Vel_Feature (1D-CNN)
   python scripts/s4_postexam_improve.py     # After: PostExamCNN1D (팔 수평 속도 + 3D 하체 특징)
   ```
   *(※ 선택 실행 — 조건 비교 실험: `s0_condition_comparison.py`, `s2_0_postprocess_comparison.py`, `s4_0_mlp_condition_comparison.py`, `s4_1_cnn_condition_comparison.py`, `s4_2_cnn_mlp_comparison.py`)*

4. **미학습 테스트셋(Open-Set) 평가 및 Before vs After 혼동 행렬 생성**
   ```bash
   python scripts/s5_evaluate_test.py
   ```

---

## 3. How to Run the Demo (Inference & Rep Counting)

학습된 최종 모델(`checkpoints/final_cnn1d_postexam.pth`)과 학습 데이터 기반 SVD PC1 프로파일(`checkpoints/rep_profiles.json`)을 불러와, 미학습 테스트 키포인트에 대한 **종목 분류 및 반복 횟수 자동 카운팅**을 실행합니다.

```bash
python scripts/s6_predict_and_count.py
```

- **출력 결과물:**
  - 반복 횟수 집계 표: `results/06_test_rep_counts.csv`
  - 파일별 PC1 움직임 파형 및 피크 감지 그래프: `results/graphs/step6_reps/*.png`
  - 전체 성공 파일 반복 횟수 요약 그래프: `results/graphs/06_test_rep_summary_postexam.png`

---

## 4. Results Summary

### 4-1. 데이터셋 및 전처리·분할 개선
- **데이터 격리:** 학습·검증(Kaggle 공개 실사 영상 45개 → 길이 균형 분할 `Train 426 / Val 110`)과 테스트(본인 자취방 직접 촬영 `Known 25클립 + Unknown 20클립 = 총 45클립`)를 인물·장소·조명 기준으로 100% 분리
- **후처리 효과 (`P5_Adv_SG15`, 종합 93.5점 1위):**
  - 평균 관절 떨림(`Mean Jerk`): `0.0575 → 0.0078` (**약 86% 감소**)
  - 허벅지 뼈 길이 표준편차(`Bone Std`): `0.0268m → 0.0000m` (**스케일 왜곡 제거**)

### 4-2. 모델 비교 및 미학습 Open-Set 최종 성능

| 단계 / 모델 | 평가 데이터 | 핵심 지표 | 비고 |
| :--- | :---: | :--- | :--- |
| **Baseline MLP** (`M3_BatchNorm`) | Val (110 seq) | Acc `0.900` / Macro F1 `0.840` / Loss `0.376` | `Flatten()` 구조로 시간 순서 정보 소실 |
| **1D-CNN Before** (`C5_Vel_Feature`) | Val (110 seq) | Acc `0.900` / Macro F1 `0.840` / Loss `0.370` | 속도 피처(`ΔX`) 결합, 백본 모델 확정 |
| **Before** (`C5_Vel_Feature`) | **Unseen Test (45 clips)** | Total `48.9%` · Known `84.0%` · Unk `5.0%` (`1/20`) | 서 있는 OOD의 `lunge` 오분류 14건 집중 |
| **After (`PostExamCNN1D + Kinematic Gate`)** | **Unseen Test (45 clips)** | **Total `82.2%` (+33.3%p)** · **Known `84.0%`** · **Unk `80.0%` (`16/20`)** | `unknown→lunge` 0건 해소, `situp`·`squat` 5/5 |

### 4-3. 주요 산출물 위치 및 한계
- **결과 그래프:** `results/graphs/` 폴더에 혼동 행렬(`05_openset_cm_before_vs_after.png`), 학습 곡선, 전처리·분할 비교 그래프 및 Step 6 파형 그래프 수록
- **관찰된 한계:** 바닥 자세의 자기 가려짐(`situp ↔ russiantwist`), 단일 카메라 Z축 깊이 모호성, 플랭크·교차 회전 유사 Near-OOD 4건 잔존 → 향후 3D 회전 증강, 6번째 `Other` 클래스 학습, 실시간 촬영 가드레일 UI로 보완 가능

---

## 5. Repository Structure

```text
ai_final/
├── README.md
├── requirements.txt
├── models/
│   └── action_models.py          # ActionMLP, ConfigurableCNN1D, PostExamCNN1D
├── utils/
│   └── rep_counter.py            # 학습 데이터 SVD PC1 기반 반복 횟수 카운팅
├── scripts/
│   ├── s0 ~ s6_*.py              # 추출 비교 · 후처리 · 분할 · 학습 · 평가 · 카운팅
├── data/
│   ├── raw_keypoints/            # 학습용 3D 키포인트 (.npz)
│   ├── test_keypoints/           # 미학습 테스트용 3D 키포인트 (.npz)
│   ├── dataset/                  # 분할된 시퀀스 및 labels.json
│   └── ...                       # (원본 영상 raw_videos*/ 제외)
├── checkpoints/
│   ├── final_cnn1d.pth           # 평가 전 기준선 1D-CNN 가중치
│   ├── final_cnn1d_postexam.pth  # 최종 개선 PostExamCNN1D 가중치
│   └── rep_profiles.json         # 종목별 SVD PC1 반복 패턴 프로파일
└── results/
    ├── 06_test_rep_counts.csv
    └── graphs/                   # 혼동 행렬 및 주요 실험·카운팅 시각화 이미지
```
