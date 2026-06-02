"""
미션 상태 머신 (Mission FSM)
==============================
경기 전체 미션을 상태(state) 단위로 관리한다.

상태:
  WAIT_START      — 시작 신호등 파란불(녹색) 대기
  CONE_SLALOM     — LiDAR 라바콘 슬라럼
  LANE_FOLLOW     — 일반 차선 추종 (기본 상태)
  PEDESTRIAN_STOP — 보행자 회피 정지
  AVOID_VEHICLE   — 차량 회피 차선 변경
  SCHOOL_ZONE     — 어린이 보호구역 저속
  TURN_DECISION   — 4구 신호등 앞 좌회전 결정
  SHORTCUT_TURN   — 좌회전 지름길 동작
  FINISH          — 3바퀴 완료, 정지

각 상태는 (drive_mode, speed_cap, state, note) 를 출력한다.

drive_mode:
  'lane'   : 차선 추종 (LaneDrive)
  'cone'   : 라바콘 슬라럼 (ConeDrive)
  'stop'   : 즉시 정지
  'avoid_left' / 'avoid_right' : 차선 변경
  'turn_left' : 좌회전 고정 각도
"""
import time


# 상태 상수
S_WAIT_START    = 'WAIT_START'
S_CONE          = 'CONE_SLALOM'
S_LANE          = 'LANE_FOLLOW'
S_PED_STOP      = 'PEDESTRIAN_STOP'
S_AVOID_VEH     = 'AVOID_VEHICLE'
S_SCHOOL        = 'SCHOOL_ZONE'
S_TURN_DECISION = 'TURN_DECISION'
S_SHORTCUT      = 'SHORTCUT_TURN'
S_FINISH        = 'FINISH'

# 속도 프리셋
SPEED_NORMAL = 18.0
SPEED_CONE   = 18.0
SPEED_AVOID  = 7.0
SPEED_SCHOOL = 10.0
SPEED_TURN   = 10.0
SPEED_STOP   = 0.0

# 임계값
CONE_ENTER_CNT       = 3
CONE_EXIT_CNT        = 0
PED_DIST_BRAKE       = 1.8       # 보행자 추정 거리 (m) 이하면 정지
PED_DIST_RESUME      = 2.4       # 그 이상이면 출발 복귀
VEH_DIST_AVOID       = 2.6       # 차량 추정 거리 (m) 이하면 회피
LIDAR_EMERGENCY      = 0.55      # 정면 LiDAR 가 너무 가까우면 무조건 정지
TURN_TL_NEAR_H       = 30        # 4구 신호등 박스가 이 정도 커야 결정 시도
SCHOOL_CONFIRM_FR    = 3         # N 프레임 연속 검출 시 보호구역 토글
AVOID_DURATION_S     = 1.8       # 차선 변경 지속 시간
TURN_DURATION_S      = 3.2       # 좌회전 지속 시간


class MissionFSM:

    def __init__(self):
        self.state = S_WAIT_START
        self._enter_time = time.time()

        # 보호구역 토글 누적
        self._school_active = False
        self._school_streak = 0
        self._school_undetect = 0

        # 차선 변경 / 좌회전 타이머
        self._avoid_until    = 0.0
        self._avoid_dir      = 'left'
        self._shortcut_until = 0.0

    # ─────────────────────────────────────
    # 상태 전이 도우미
    # ─────────────────────────────────────
    def _enter(self, new_state):
        if new_state != self.state:
            self.state = new_state
            self._enter_time = time.time()

    def _elapsed(self):
        return time.time() - self._enter_time

    # ─────────────────────────────────────
    # 메인 업데이트
    # ─────────────────────────────────────
    def update(self, sensors):
        """sensors: dict
          'tl_summary'    : TrafficLightClassifier.summarize()
          'cone_count'    : int
          'lidar_min'     : float
          'yolo_targets'  : recognition.obstacle.analyze_yolo_targets()
          'school_zone'   : bool  (이번 프레임 보호구역 표지 검출 여부)
          'lap'           : int
        """
        tl    = sensors.get('tl_summary', {})
        cc    = sensors.get('cone_count', 0)
        lmin  = sensors.get('lidar_min', float('inf'))
        yt    = sensors.get('yolo_targets', {})
        sz    = sensors.get('school_zone', False)
        lap   = sensors.get('lap', 0)

        person  = yt.get('person',  {'present': False, 'estimated_dist': 999})
        vehicle = yt.get('vehicle', {'present': False, 'estimated_dist': 999})

        # 보호구역 토글 (CONFIRM 프레임 연속 검출 시 토글)
        if sz:
            self._school_streak += 1
            self._school_undetect = 0
            if self._school_streak == SCHOOL_CONFIRM_FR:
                self._school_active = not self._school_active
        else:
            self._school_undetect += 1
            if self._school_undetect > 5:
                self._school_streak = 0

        # ─── 상태별 처리 ──────────────────────
        if self.state == S_WAIT_START:
            # 파란불(녹색) 보이면 출발 — 라바콘 모드로 진입
            if tl.get('present') and tl.get('has_green') and not tl.get('has_red'):
                self._enter(S_CONE)
            return self._out('stop', SPEED_STOP, 'Waiting for green')

        if self.state == S_CONE:
            # 라바콘이 충분히 사라지고 시간이 좀 지나면 차선 추종으로 전이
            if cc <= CONE_EXIT_CNT and self._elapsed() > 3.0:
                self._enter(S_LANE)
                return self._out('lane', SPEED_NORMAL, 'Cone done')
            return self._out('cone', SPEED_CONE, f'Cone (cnt={cc})')

        if self.state == S_SHORTCUT:
            if time.time() >= self._shortcut_until:
                self._enter(S_LANE)
                return self._out('lane', SPEED_NORMAL, 'Shortcut done')
            return self._out('turn_left', SPEED_TURN, 'Executing left turn')

        if self.state == S_PED_STOP:
            if not person['present'] or person['estimated_dist'] > PED_DIST_RESUME:
                self._enter(S_LANE)
                return self._out('lane', SPEED_NORMAL, 'Pedestrian cleared')
            return self._out('stop', SPEED_STOP, 'Pedestrian')

        if self.state == S_AVOID_VEH:
            if time.time() >= self._avoid_until:
                self._enter(S_LANE)
                return self._out('lane', SPEED_NORMAL, 'Avoid done')
            mode = 'avoid_left' if self._avoid_dir == 'left' else 'avoid_right'
            return self._out(mode, SPEED_AVOID, f'Avoid {self._avoid_dir}')

        # ─── 기본 상태 LANE_FOLLOW (글로벌 우선순위 트리거) ───

        # 1) 비상 정지
        if lmin < LIDAR_EMERGENCY:
            return self._out('stop', SPEED_STOP, f'Emergency lidar={lmin:.2f}')

        # 2) 보행자 충돌 임박
        if person['present'] and person['estimated_dist'] < PED_DIST_BRAKE:
            self._enter(S_PED_STOP)
            return self._out('stop', SPEED_STOP, 'Pedestrian close')

        # 3) 전방 차량 회피
        if vehicle['present'] and vehicle['estimated_dist'] < VEH_DIST_AVOID:
            # 차량이 우측이면 좌측으로, 좌측이면 우측으로 회피
            self._avoid_dir = 'left' if vehicle['side'] == 'right' else 'right'
            self._avoid_until = time.time() + AVOID_DURATION_S
            self._enter(S_AVOID_VEH)
            mode = 'avoid_left' if self._avoid_dir == 'left' else 'avoid_right'
            return self._out(mode, SPEED_AVOID, f'Avoid vehicle ({vehicle["side"]})')

        # 4) 4구 신호등 좌회전 (lap >= 1 부터)
        if (lap >= 1
                and tl.get('present')
                and tl.get('has_arrow')
                and tl.get('biggest_box_h', 0) > TURN_TL_NEAR_H
                and lmin > 1.6):     # 정면에 경찰차 없을 때만
            self._shortcut_until = time.time() + TURN_DURATION_S
            self._enter(S_SHORTCUT)
            return self._out('turn_left', SPEED_TURN, 'Shortcut!')

        # 5) 3바퀴 완료 → 종료
        if lap >= 3:
            self._enter(S_FINISH)
            return self._out('stop', SPEED_STOP, '3 laps done')

        # 6) 어린이 보호구역
        if self._school_active:
            return self._out('lane', SPEED_SCHOOL, 'SCHOOL ZONE')

        # 기본
        return self._out('lane', SPEED_NORMAL, f'lap={lap}')

    # ─────────────────────────────────────
    def _out(self, mode, speed, note):
        return {'mode': mode, 'speed_cap': speed,
                'state': self.state, 'note': note,
                'school_zone': self._school_active}

    # 외부에서 상태/플래그 조회
    @property
    def school_zone_active(self):
        return self._school_active
