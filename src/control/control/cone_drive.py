"""
라바콘 슬라럼 제어
====================
좌·우 라바콘 군집의 가까운 1~2개를 평균 내어 중심선의 heading 을 추정한 뒤,
그 방향으로 조향한다. 한쪽만 보이면 LANE_HALF_WIDTH 만큼 offset 으로 추정.
"""
import math
import numpy as np


LANE_HALF_WIDTH = 0.55     # 라바콘 간 통로 폭의 절반 (m)
HEADING_GAIN    = 90.0     # rad → angle (deg) 게인
ANGLE_MAX       = 50.0
USE_N_NEAR      = 2        # 가까운 N 개 평균


class ConeDrive:

    def __init__(self):
        self.last_angle = 0.0

    def _avg_near(self, cones):
        if not cones:
            return None
        pts = np.array(cones[:USE_N_NEAR], dtype=np.float32)
        return np.mean(pts, axis=0)

    def update(self, left_cones, right_cones):
        """반환: 조향각 (deg, 양수=우회전)"""
        lc = self._avg_near(left_cones)
        rc = self._avg_near(right_cones)

        if lc is not None and rc is not None:
            target = (lc + rc) / 2.0           # 두 콘 줄 사이 중심
        elif lc is not None:
            target = lc - np.array([0, LANE_HALF_WIDTH])     # 좌측 콘에서 우측으로 offset
        elif rc is not None:
            target = rc + np.array([0, LANE_HALF_WIDTH])     # 우측 콘에서 좌측으로 offset
        else:
            # 콘 못 잡으면 직진 (서서히 0 으로)
            self.last_angle *= 0.85
            return self.last_angle

        # target 방향각 (x 전방, y 좌측) — y/x atan2
        # y>0 이면 목표가 좌측 → 좌회전(angle<0)
        heading = math.atan2(target[1], target[0])   # rad
        raw_angle = -HEADING_GAIN * heading           # 좌측 양수→음수(좌회전)
        raw_angle = float(np.clip(raw_angle, -ANGLE_MAX, ANGLE_MAX))
        # 평활
        self.last_angle = 0.6 * raw_angle + 0.4 * self.last_angle
        return self.last_angle
