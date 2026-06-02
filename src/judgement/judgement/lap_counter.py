"""
랩(바퀴) 카운터
=================
출발선 머리 위의 3구 신호등을 랜드마크로 사용한다.
- 큰 박스가 보였다가 사라지면(=신호등을 지나친 것으로 추정) lap +1
- 너무 짧은 간격으로 중복 카운트되지 않도록 디바운스 (MIN_LAP_INTERVAL)
"""

NEAR_BOX_H        = 55      # 신호등 박스 높이 (320x240 기준)
MIN_LAP_INTERVAL  = 25.0    # 같은 출발선 중복 카운트 방지 (초)


class LapCounter:

    def __init__(self):
        self.lap = 0
        self._was_near = False
        self._last_lap_time = -1e9

    def update(self, now_sec: float, biggest_box_h: int, present: bool) -> int:
        """매 프레임 호출.
           신호등이 가까이 보였다가(near) 사라지거나 멀어지면 lap +1."""
        near = present and (biggest_box_h >= NEAR_BOX_H)
        if self._was_near and not near:
            if now_sec - self._last_lap_time > MIN_LAP_INTERVAL:
                self.lap += 1
                self._last_lap_time = now_sec
        self._was_near = near
        return self.lap

    def reset(self):
        self.lap = 0
        self._was_near = False
        self._last_lap_time = -1e9
