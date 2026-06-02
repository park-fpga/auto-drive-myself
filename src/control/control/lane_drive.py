import numpy as np

ANGLE_GAIN = 2.5    # P 게인 — 작을수록 부드러움
D_GAIN     = 0.0    # D 항 — 검출 노이즈 증폭하므로 끔
ANGLE_MAX  = 250.0
ALPHA      = 0.5    # 출력 LP 필터 — 작을수록 강한 스무딩


class LaneDrive:

    def __init__(self):
        self.last_angle       = 0.0
        self.last_lane_center = None
        self.last_error       = 0.0

    def update(self, lane_center: float, img_width: int, lane_detected: bool) -> float:
        if lane_detected:
            self.last_lane_center = lane_center
        elif self.last_lane_center is not None:
            lane_center = self.last_lane_center

        error      = lane_center - img_width / 2
        error_diff = error - self.last_error
        self.last_error = error

        raw_angle = ANGLE_GAIN * error + D_GAIN * error_diff
        smooth    = ALPHA * raw_angle + (1 - ALPHA) * self.last_angle
        angle     = float(np.clip(smooth, -ANGLE_MAX, ANGLE_MAX))

        self.last_angle = angle
        return angle
