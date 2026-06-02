"""
회피 / 좌회전 단순 제어
========================
FSM 이 모드와 지속 시간을 관리하므로, 제어기는 고정 조향각만 출력한다.
"""


# 조향 강도 (시뮬레이터 angle 단위 ≈ degree)
LANE_CHANGE_ANGLE = 35.0
LEFT_TURN_ANGLE   = 80.0


class AvoidanceDrive:

    def lane_change_angle(self, direction='left'):
        return -LANE_CHANGE_ANGLE if direction == 'left' else LANE_CHANGE_ANGLE

    def left_turn_angle(self):
        return -LEFT_TURN_ANGLE
