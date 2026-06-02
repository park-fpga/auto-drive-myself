"""
차선 판단 — 멀티-y 샘플링으로 경로(path) 형태의 lane_center 계산
==================================================================
단일 y 평가의 한계(곡선 둔감, dash 미검출 시 점프)를 해결하기 위해
여러 y 지점에서 각각 lane_center 를 계산해 가까운→먼 점들의 평균을 사용.

좌·우 흰선까지 함께 받아 노란선이 일시 미검출이어도 path 가 끊기지 않는다.

우선순위 (좋은 정보 → 덜 좋은 정보):
  lane 2 기준:
    1) 노란 + 우흰   → 두 점 중간 = 정확한 lane 2 중심
    2) 좌흰 + 우흰   → (좌 + 3·우) / 4   (도로 폭으로 lane 2 중심 추정)
    3) 노란만        → 노란 + YELLOW_TARGET_OFFSET
    4) 우흰만        → 우 - WHITE_OFFSET_2
    5) 좌흰만        → 좌 + 1.5 × WHITE_OFFSET_2   (최후 수단)
  lane 1 기준은 대칭으로.
"""
import numpy as np

# ── BEV 기준 캘리브레이션 ──
YELLOW_TARGET   = 100   # 2차선: 노란선 목표 BEV x (왼쪽)
YELLOW_TARGET_1 = 205   # 1차선: 노란선 목표 BEV x (오른쪽)
WHITE_OFFSET_2  = 100   # 2차선: 우 흰선 - lane 중앙 거리
WHITE_OFFSET_1  = 100   # 1차선: 좌 흰선 + lane 중앙 거리

# ── 멀티-y 샘플링 위치 (BEV y, 작을수록 멀리) ──
Y_SAMPLES = [60, 100, 140, 180]
# 멀리 있는 점에 더 큰 가중 (곡선 앞서 반응)
Y_WEIGHTS = [0.40, 0.30, 0.20, 0.10]

# ── 시간 평활 ──
PATH_EMA   = 0.5   # 각 path 점 EMA: new × 0.5 + old × 0.5
CENTER_EMA = 0.5   # 최종 lane_center EMA


def _poly(fit, y):
    return float(np.polyval(fit, y)) if fit is not None else None


class LaneJudgement:

    def __init__(self):
        self._current_lane = 2
        self._initialized  = False
        self._lane_width   = 120.0
        # 각 y 별 EMA 캐시 (path 점들)
        self._path_ema = {y: None for y in Y_SAMPLES}
        # 최종 lane_center EMA
        self._center_ema = None

    def set_lane(self, lane: int):
        self._current_lane = int(lane)
        self._initialized  = True

    @property
    def current_lane(self) -> int:
        return self._current_lane

    # ─────────────────────────────────────────────────
    # 한 y 위치에서의 lane_center 계산 (현재 차선 기준)
    # ─────────────────────────────────────────────────
    def _center_at(self, y, yellow_fit, left_fit, right_fit):
        yx  = _poly(yellow_fit, y)
        lwx = _poly(left_fit,   y)
        rwx = _poly(right_fit,  y)

        cur = self._current_lane
        LW  = self._lane_width

        if cur == 2:
            if yx is not None and rwx is not None:
                return (yx + rwx) / 2.0
            if lwx is not None and rwx is not None:
                return (lwx + 3.0 * rwx) / 4.0
            if yx is not None:
                return yx + (160 - YELLOW_TARGET)        # ≈ yx + 60
            if rwx is not None:
                return rwx - WHITE_OFFSET_2
            if lwx is not None:
                return lwx + 1.5 * WHITE_OFFSET_2
        else:  # lane 1
            if yx is not None and lwx is not None:
                return (lwx + yx) / 2.0
            if lwx is not None and rwx is not None:
                return (3.0 * lwx + rwx) / 4.0
            if yx is not None:
                return yx - (YELLOW_TARGET_1 - 160)       # ≈ yx - 45
            if lwx is not None:
                return lwx + WHITE_OFFSET_1
            if rwx is not None:
                return rwx - 1.5 * WHITE_OFFSET_1
        return None

    # ─────────────────────────────────────────────────
    # 메인 — 다항식 fit 들로부터 lane_center 산출
    # ─────────────────────────────────────────────────
    def update(self, yellow_fit, left_fit, right_fit, img_width: int) -> float:
        w = img_width

        # 최초 1회 현재 차선 자동 감지 (노란선이 BEV 좌측이면 lane 2)
        if not self._initialized and yellow_fit is not None:
            yx_btm = _poly(yellow_fit, 200)
            if yx_btm is not None:
                self._current_lane = 2 if yx_btm < w / 2 else 1
                self._initialized  = True

        # 차선 폭 캐시 — 노란 + 우흰 쌍이 둘 다 있으면 갱신 (lane 2 기준)
        if yellow_fit is not None and right_fit is not None:
            yx_m = _poly(yellow_fit, 120)
            rx_m = _poly(right_fit,  120)
            if yx_m is not None and rx_m is not None:
                detected_w = rx_m - yx_m
                if 50 < detected_w < 220:
                    self._lane_width = 0.5 * detected_w + 0.5 * self._lane_width

        # 1) 멀티-y path 점 계산 + EMA
        path_smoothed = []
        weights       = []
        for y, base_w in zip(Y_SAMPLES, Y_WEIGHTS):
            raw = self._center_at(y, yellow_fit, left_fit, right_fit)
            if raw is None:
                continue
            prev = self._path_ema[y]
            sm   = raw if prev is None else PATH_EMA * raw + (1 - PATH_EMA) * prev
            self._path_ema[y] = sm
            path_smoothed.append(sm)
            weights.append(base_w)

        # 2) 가중 평균 → 최종 lane_center
        if path_smoothed:
            total_w = sum(weights)
            blended = sum(p * wgt for p, wgt in zip(path_smoothed, weights)) / total_w
        else:
            # 아무것도 못 잡음 — 이전 EMA 유지 (없으면 화면 중앙)
            blended = self._center_ema if self._center_ema is not None else w / 2.0

        # 3) 최종 EMA
        self._center_ema = (blended if self._center_ema is None
                            else CENTER_EMA * blended + (1 - CENTER_EMA) * self._center_ema)
        return float(self._center_ema)
