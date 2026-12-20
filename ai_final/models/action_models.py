import torch
import torch.nn as nn


class ActionMLP(nn.Module):
    """제공된 기본 베이스라인 MLP (시계열을 1D로 펼쳐 분류)"""
    def __init__(self, input_size=30 * 99, num_classes=5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ConfigurableMLP(nn.Module):
    """best_mlp_config.json 설정(M3_BatchNorm 등)을 그대로 로드하는 MLP"""
    def __init__(
        self,
        input_size=30 * 99,
        num_classes=5,
        hidden_dims=(128, 64),
        use_bn=True,
        dropout=0.3,
        act="relu",
    ):
        super().__init__()
        act_map = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
        act_layer = act_map[act]

        layers = [nn.Flatten()]
        in_dim = input_size
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            if use_bn:
                layers.append(nn.BatchNorm1d(h))
            layers.append(act_layer())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class ActionCNN1D(nn.Module):
    """기본 1D-CNN 분류기"""
    def __init__(self, in_features=99, num_classes=5, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: (B, 30, 99) -> Conv1d 입력 (B, 99, 30)
        x = x.transpose(1, 2)
        feat = self.conv(x).squeeze(-1)
        return self.fc(feat)


class ConfigurableCNN1D(nn.Module):
    """평가 전 기준 모델(C5_Vel_Feature): 채널, 커널, 풀링, 속도(Velocity) 피처 조합"""
    def __init__(
        self,
        in_features=99,
        num_classes=5,
        channels=(64, 32),
        kernels=(5, 3),
        dropout=0.4,
        pool="avg",
        use_velocity=False,
    ):
        super().__init__()
        self.use_velocity = use_velocity
        self.pool_type = pool
        c1, c2 = channels
        k1, k2 = kernels
        actual_in = in_features * 2 if use_velocity else in_features

        self.conv = nn.Sequential(
            nn.Conv1d(actual_in, c1, kernel_size=k1, padding=k1 // 2),
            nn.BatchNorm1d(c1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2),
            nn.BatchNorm1d(c2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        fc_in = c2 * 2 if pool == "avgmax" else c2
        self.fc = nn.Linear(fc_in, num_classes)

    def forward(self, x):
        # x: (B, 30, 99)
        if self.use_velocity:
            vel = torch.zeros_like(x)
            vel[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
            x = torch.cat([x, vel], dim=-1)  # (B, 30, 198)

        x = self.conv(x.transpose(1, 2))
        if self.pool_type == "avgmax":
            feat = torch.cat([x.mean(dim=-1), x.max(dim=-1).values], dim=1)
        else:
            feat = x.mean(dim=-1)
        return self.fc(feat)


class PostExamCNN1D(nn.Module):
    """
    [평가 이후 변경 사항 v4: 회전 불변 3D 보폭 비율 기반 스쿼트/런지 분리]
    1) _align_pelvis_yaw 제거 -> 측면 스쿼트·푸쉬업 Z축 회전 왜곡 차단
    2) [1번 답안] 팔(13~22) 수평(X, Z) 속도 가중치 -> 러시안 트위스트 개선
    3) [5번 답안] 카메라 각도에 무관한 회전 불변 고유 특징 4종 추가:
                  양 발목 3D 거리 비율, 양 무릎 3D 거리 비율, 무릎·뒤꿈치 높이 차
    """
    def __init__(
        self,
        in_features=99,
        num_classes=5,
        channels=(64, 32),
        kernels=(7, 5),
        dropout=0.4,
        arm_lat_weight=1.3,
        use_arm_lateral=True,
        use_class_intrinsic=True,
        leg_ap_weight=1.0,
        squat_vert_weight=1.0,
        squat_anchor_weight=1.5,
    ):
        super().__init__()
        self.arm_lat_weight = arm_lat_weight
        self.use_arm_lateral = use_arm_lateral
        self.use_class_intrinsic = use_class_intrinsic
        self.squat_anchor_weight = squat_anchor_weight

        c1, c2 = channels
        k1, k2 = kernels
        actual_in = in_features * 2 + (4 if use_class_intrinsic else 0)

        self.conv = nn.Sequential(
            nn.Conv1d(actual_in, c1, kernel_size=k1, padding=k1 // 2),
            nn.BatchNorm1d(c1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2),
            nn.BatchNorm1d(c2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.fc = nn.Linear(c2, num_classes)

    def _extract_invariant_leg_features(self, pts: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        # 체격·카메라 거리에 무관하도록 허벅지 길이로 정규화
        l_thigh = torch.norm(pts[:, :, 23, :] - pts[:, :, 25, :], dim=-1, keepdim=True)
        r_thigh = torch.norm(pts[:, :, 24, :] - pts[:, :, 26, :], dim=-1, keepdim=True)
        thigh_len = 0.5 * (l_thigh + r_thigh) + eps

        # 1) 양 발목 3D 거리 비율 (회전 불변: 스쿼트 ~0.9 / 런지 ~2.0)
        ankle_dist = torch.norm(pts[:, :, 27, :] - pts[:, :, 28, :], dim=-1, keepdim=True) / thigh_len
        # 2) 양 무릎 3D 거리 비율 (회전 불변: 스쿼트 작음 / 런지 큼)
        knee_dist = torch.norm(pts[:, :, 25, :] - pts[:, :, 26, :], dim=-1, keepdim=True) / thigh_len
        # 3) 양 무릎 높이 차 (스쿼트 ~0 / 런지 큼)
        knee_y_diff = torch.abs(pts[:, :, 25, 1:2] - pts[:, :, 26, 1:2]) / thigh_len
        # 4) 양 뒤꿈치 높이 차 (스쿼트 ~0 / 런지 뒷발 들림)
        heel_y_diff = torch.abs(pts[:, :, 29, 1:2] - pts[:, :, 30, 1:2]) / thigh_len

        return torch.cat(
            [ankle_dist, knee_dist, knee_y_diff, heel_y_diff], dim=-1
        ) * self.squat_anchor_weight

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        pts = x.view(B, T, 33, 3)

        vel_3d = torch.zeros_like(pts)
        vel_3d[:, 1:, :, :] = pts[:, 1:, :, :] - pts[:, :-1, :, :]

        # [1번 답안] 러시안 트위스트: 팔(13~22) 수평(X, Z) 속도 완만 증폭
        if self.use_arm_lateral and self.arm_lat_weight != 1.0:
            vel_3d = vel_3d.clone()
            vel_3d[:, :, 13:23, 0] *= self.arm_lat_weight
            vel_3d[:, :, 13:23, 2] *= self.arm_lat_weight

        feats = [pts.reshape(B, T, 99), vel_3d.reshape(B, T, 99)]

        # [5번 답안] 회전 불변 스쿼트/런지 고유 특징 4종 결합
        if self.use_class_intrinsic:
            feats.append(self._extract_invariant_leg_features(pts))

        h = torch.cat(feats, dim=-1)
        h = self.conv(h.transpose(1, 2))
        return h.mean(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))