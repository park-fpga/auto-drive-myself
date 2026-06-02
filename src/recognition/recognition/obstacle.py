"""
장애물 인식 (LiDAR + YOLO 융합)
================================
- LiDAR: 전방 sector 의 최근접 거리 → 비상 정지 판단
- YOLO 박스 크기 / 위치 → 보행자·차량까지의 대략 거리 + 좌·우 측면
"""
import math
import numpy as np


def forward_min_distance(ranges, angle_min, angle_increment, fov_deg=30):
    """전방 ±fov_deg/2 영역 내 최소 거리 (m). 데이터 없으면 inf"""
    if ranges is None or len(ranges) == 0:
        return float('inf')
    arr = np.asarray(ranges, dtype=np.float32)
    n = len(arr)
    angles = angle_min + np.arange(n, dtype=np.float32) * angle_increment
    half = math.radians(fov_deg / 2.0)
    mask = (np.abs(angles) < half) & np.isfinite(arr) & (arr > 0.05)
    if not np.any(mask):
        return float('inf')
    return float(np.min(arr[mask]))


def sector_min_distance(ranges, angle_min, angle_increment, center_deg, fov_deg=20):
    """특정 방향 중심으로 sector 내 최소 거리 (좌·우 차선 확인용)"""
    if ranges is None or len(ranges) == 0:
        return float('inf')
    arr = np.asarray(ranges, dtype=np.float32)
    n = len(arr)
    angles = angle_min + np.arange(n, dtype=np.float32) * angle_increment
    center = math.radians(center_deg)
    half = math.radians(fov_deg / 2.0)
    mask = (np.abs(angles - center) < half) & np.isfinite(arr) & (arr > 0.05)
    if not np.any(mask):
        return float('inf')
    return float(np.min(arr[mask]))


def analyze_yolo_targets(yolo_result, img_w, img_h):
    """YOLO 결과에서 보행자/차량 정보 추출.
       박스 높이가 클수록 가깝다는 휴리스틱으로 거리 추정.

       반환:
         {
           'person':  {'present': bool, 'cx': int, 'box_h': int,
                       'estimated_dist': float, 'side': 'left'|'right'|None},
           'vehicle': {...},
         }
    """
    info = {
        'person':  {'present': False, 'cx': 0, 'box_h': 0,
                    'estimated_dist': 999.0, 'side': None},
        'vehicle': {'present': False, 'cx': 0, 'box_h': 0,
                    'estimated_dist': 999.0, 'side': None},
    }
    if yolo_result is None:
        return info
    boxes = yolo_result.boxes
    if boxes is None or len(boxes) == 0:
        return info

    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        if cls_id not in (0, 2):    # 0=person, 2=car
            continue
        x1, y1, x2, y2 = map(int, boxes.xyxy[i])
        h = y2 - y1
        if h <= 0:
            continue
        cx = (x1 + x2) // 2
        # 거리 추정: 박스 높이 ~ img_h/2 면 약 3 m 라고 가정
        est_dist = max(0.5, 3.0 * (img_h / 2.0) / h)
        side = 'left' if cx < img_w / 2 else 'right'
        key = 'person' if cls_id == 0 else 'vehicle'
        if est_dist < info[key]['estimated_dist']:
            info[key] = {
                'present': True, 'cx': cx, 'box_h': int(h),
                'estimated_dist': float(est_dist), 'side': side,
            }
    return info
