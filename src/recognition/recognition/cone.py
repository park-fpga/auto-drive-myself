"""
라바콘 인식 (LiDAR 기반)
=========================
LaserScan 의 ranges 배열을 차량 좌표계(x: 전방, y: 좌측) 점군으로 변환한 뒤,
전방 시야 안의 근거리 점들을 그리디 클러스터링해서 라바콘 후보 위치를 추출한다.

좌표:
  차량 위치 = (0, 0). x>0 전방, y>0 좌측.
"""
import math
import numpy as np


# ── 검출 파라미터 ────────────────────────────────
MAX_RANGE   = 3.5     # 전방 탐지 최대 거리 (m)
MIN_RANGE   = 0.20    # 자기 차체 반사 무시
FOV_DEG     = 120     # 전방 시야각 (총 폭, 좌우 ±60도)
CLUSTER_GAP = 0.30    # 인접 점-점 거리 < 이 값이면 같은 클러스터
MIN_PTS     = 1       # 라바콘은 작아서 1점도 인정


def scan_to_points(ranges, angle_min, angle_increment):
    """LaserScan ranges → (N, 2) numpy 배열 (차량 좌표계 x, y)"""
    if ranges is None or len(ranges) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.asarray(ranges, dtype=np.float32)
    n = len(arr)
    angles = angle_min + np.arange(n, dtype=np.float32) * angle_increment

    valid = np.isfinite(arr) & (arr > MIN_RANGE) & (arr < MAX_RANGE)
    arr = arr[valid]
    angles = angles[valid]

    x = arr * np.cos(angles)
    y = arr * np.sin(angles)
    return np.stack([x, y], axis=1)


def _filter_fov(pts):
    if len(pts) == 0:
        return pts
    angles = np.arctan2(pts[:, 1], pts[:, 0])
    half = math.radians(FOV_DEG / 2.0)
    return pts[np.abs(angles) < half]


def _cluster(pts):
    """각도순 정렬 후 인접 점 거리 기반 그리디 클러스터링."""
    if len(pts) == 0:
        return []
    angles = np.arctan2(pts[:, 1], pts[:, 0])
    order = np.argsort(angles)
    pts = pts[order]

    clusters = []
    current = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - current[-1]) < CLUSTER_GAP:
            current.append(p)
        else:
            if len(current) >= MIN_PTS:
                clusters.append(np.mean(current, axis=0))
            current = [p]
    if len(current) >= MIN_PTS:
        clusters.append(np.mean(current, axis=0))
    return clusters


def detect_cones(ranges, angle_min, angle_increment):
    """라바콘 군집을 좌·우로 분리해서 (left_cones, right_cones) 반환.
       각 리스트는 차량에 가까운 순서로 정렬된 (x, y) 튜플."""
    pts = scan_to_points(ranges, angle_min, angle_increment)
    pts = _filter_fov(pts)
    if len(pts) == 0:
        return [], []
    centers = _cluster(pts)
    if not centers:
        return [], []
    left  = sorted([c for c in centers if c[1] >  0.05], key=lambda p: p[0])
    right = sorted([c for c in centers if c[1] < -0.05], key=lambda p: p[0])
    return [tuple(c) for c in left], [tuple(c) for c in right]


def count_close_cones(ranges, angle_min, angle_increment, max_dist=2.5):
    """근거리(max_dist 이내) 라바콘 후보 개수 — 라바콘 구간 진입/이탈 판단용."""
    left, right = detect_cones(ranges, angle_min, angle_increment)
    return sum(1 for c in left + right if c[0] < max_dist)
