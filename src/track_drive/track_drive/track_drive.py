#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#=============================================================================
# 국민대학교 제9회 자율주행 경진대회 — 예선 과제 #1
#
# 아키텍처: 인지(recognition) → 판단(judgement) → 제어(control) 3계층
#
# [인지]
#   recognition.lane            차선 BEV + 슬라이딩 윈도우
#   recognition.yolo            YOLO 신호등·보행자·차량 검출
#   recognition.cone            LiDAR 라바콘 클러스터링
#   recognition.obstacle        LiDAR 전방 거리 + YOLO 박스 거리 추정
#   recognition.sign            노란 보호구역 문구 검출
#
# [판단]
#   judgement.lane_judgement      차선 fit → lane_center
#   judgement.traffic_light_classifier  신호등 색·화살표 + 확정 buffer
#   judgement.lap_counter         3구 신호등 박스 크기로 lap 카운트
#   judgement.mission_fsm         9 상태 FSM (출발/콘/차선/회피/지름길/종료)
#
# [제어]
#   control.lane_drive            차선 PD 조향
#   control.cone_drive            라바콘 슬라럼 조향
#   control.avoidance_drive       차선변경/좌회전 고정 조향
#=============================================================================
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge

from xycar_msgs.msg import XycarMotor
from sensor_msgs.msg import Image, LaserScan

# 인지
from recognition.lane     import detect_lanes
from recognition.yolo     import YoloDetector
from recognition.cone     import detect_cones, count_close_cones
from recognition.obstacle import forward_min_distance, analyze_yolo_targets
from recognition.sign     import detect_school_zone_text

# 판단
from judgement.lane_judgement           import LaneJudgement
from judgement.traffic_light_classifier import TrafficLightClassifier
from judgement.lap_counter              import LapCounter
from judgement.mission_fsm              import MissionFSM

# 제어
from control.lane_drive       import LaneDrive
from control.cone_drive       import ConeDrive
from control.avoidance_drive  import AvoidanceDrive


PROC_W, PROC_H = 320, 240
DEBUG_PATH = '/home/qkenrrltk2/xycar_ws/debug.jpg'


class TrackDriverNode(Node):

    #=========================================================================
    # 초기화
    #=========================================================================
    def __init__(self):
        super().__init__('track_driver')
        self.get_logger().info('----- Track Drive Node started -----')

        # 센서 버퍼
        self.image = None
        self.lidar = None
        self.bridge = CvBridge()

        # 인지 객체
        self.yolo = YoloDetector()
        self._yolo_tick = 0
        self._last_yolo_result = None
        self._last_tl_boxes = {}
        self._last_tl_states = {}

        # 판단 객체
        self.lane_judge    = LaneJudgement()
        self.tl_classifier = TrafficLightClassifier()
        self.lap_counter   = LapCounter()
        self.fsm           = MissionFSM()

        # 제어 객체
        self.lane_ctrl  = LaneDrive()
        self.cone_ctrl  = ConeDrive()
        self.avoid_ctrl = AvoidanceDrive()

        # 출력 버퍼
        self.motor_msg     = XycarMotor()
        self._smooth_factor = 1.0
        self._loop_tick    = 0

        # ROS
        self.motor_pub = self.create_publisher(XycarMotor, 'xycar_motor', 10)
        self.create_subscription(
            Image, '/usb_cam/image_raw/front', self._cb_camera, qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, '/scan', self._cb_lidar, qos_profile_sensor_data)

        self.get_logger().info('Track Driver ready.')

    #=========================================================================
    # 콜백
    #=========================================================================
    def _cb_camera(self, msg):
        self.image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    def _cb_lidar(self, msg):
        self.lidar = msg

    def drive(self, angle, speed):
        self.motor_msg.angle = float(angle)
        self.motor_msg.speed = float(speed)
        self.motor_pub.publish(self.motor_msg)

    #=========================================================================
    # ── 인지 단계 ──
    #=========================================================================
    def perceive(self, frame):
        """모든 인지 모듈을 호출해 sensors 딕셔너리 + 디버그 이미지 반환."""
        sensors = {}

        # 1) 차선
        lane_vis, (yellow_fit, left_fit, right_fit, w), (warped, debug_bev, _bin) = detect_lanes(frame)
        lane_center   = self.lane_judge.update(yellow_fit, left_fit, right_fit, w)
        lane_detected = (yellow_fit is not None) or (left_fit is not None) or (right_fit is not None)
        sensors['lane'] = {
            'lane_center':   lane_center,
            'lane_detected': lane_detected,
            'img_w':         w,
        }

        # 2) YOLO + 신호등 — 5 프레임에 1번
        self._yolo_tick += 1
        if self._yolo_tick % 5 == 0:
            annotated, tl_boxes = self.yolo.detect(frame)
            tl_states = self.tl_classifier.classify(frame, tl_boxes)
            self.tl_classifier.draw(annotated, tl_boxes, tl_states)
            self._last_tl_boxes  = tl_boxes
            self._last_tl_states = tl_states
            # YOLO raw 결과(boxes 다)도 보관 — 보행자/차량 분석용
            self._last_yolo_result = self.yolo.yolo_model(
                frame, verbose=False, classes=[0, 2, 9], conf=0.6)[0]
            self._yolo_annotated = annotated
        sensors['tl_summary']   = self.tl_classifier.summarize(
            self._last_tl_boxes, self._last_tl_states)
        sensors['yolo_targets'] = analyze_yolo_targets(
            self._last_yolo_result, PROC_W, PROC_H)

        # 3) LiDAR 라바콘 + 전방 거리
        if self.lidar is not None:
            am = self.lidar.angle_min
            ai = self.lidar.angle_increment
            r  = self.lidar.ranges
            sensors['cone_count']  = count_close_cones(r, am, ai, max_dist=2.5)
            left_cones, right_cones = detect_cones(r, am, ai)
            sensors['left_cones']  = left_cones
            sensors['right_cones'] = right_cones
            sensors['lidar_min']   = forward_min_distance(r, am, ai, fov_deg=30)
        else:
            sensors['cone_count']  = 0
            sensors['left_cones']  = []
            sensors['right_cones'] = []
            sensors['lidar_min']   = float('inf')

        # 4) 보호구역 표지
        sz_detected, _sz_area, _sz_vis = detect_school_zone_text(frame)
        sensors['school_zone'] = sz_detected

        # 5) 랩 카운트 (3구 신호등 박스 크기 기반)
        sensors['lap'] = self.lap_counter.update(
            time.time(),
            biggest_box_h=sensors['tl_summary'].get('biggest_box_h', 0),
            present=sensors['tl_summary'].get('present', False),
        )

        # 디버그용 추가 보관
        sensors['_lane_vis'] = lane_vis
        sensors['_warped']   = warped
        sensors['_debug_bev']= debug_bev
        return sensors

    #=========================================================================
    # ── 제어 단계 ──
    #=========================================================================
    def control(self, decision, sensors):
        """FSM 의 (mode, speed_cap) → 실제 (angle, speed) 산출."""
        mode      = decision['mode']
        speed_cap = decision['speed_cap']

        if mode == 'stop':
            return 0.0, 0.0

        if mode == 'cone':
            angle = self.cone_ctrl.update(
                sensors['left_cones'], sensors['right_cones'])
            return angle, speed_cap

        if mode in ('avoid_left', 'avoid_right'):
            d = 'left' if mode == 'avoid_left' else 'right'
            return self.avoid_ctrl.lane_change_angle(d), speed_cap

        if mode == 'turn_left':
            return self.avoid_ctrl.left_turn_angle(), speed_cap

        # 기본: 차선 추종
        lane = sensors['lane']
        angle = self.lane_ctrl.update(
            lane['lane_center'], lane['img_w'], lane['lane_detected'])
        # 큰 조향에서 속도 감쇠 (커브 안전)
        target_factor = max(0.5, 1.0 - abs(angle) / 120.0)
        if target_factor < self._smooth_factor:
            self._smooth_factor = 0.3 * target_factor + 0.7 * self._smooth_factor
        else:
            self._smooth_factor = 0.05 * target_factor + 0.95 * self._smooth_factor
        speed = speed_cap * self._smooth_factor
        return angle, speed

    #=========================================================================
    # ── 디버그 이미지 ──
    #=========================================================================
    def save_debug(self, sensors, decision, angle, speed):
        try:
            lane_vis  = sensors['_lane_vis']
            warped    = sensors['_warped']
            debug_bev = sensors['_debug_bev']

            # 위 칸: 차선 인식 + warped + sliding
            top = np.hstack([lane_vis, warped, debug_bev])

            # 아래 칸: 상태/속도/조향각 텍스트 + YOLO 박스
            h, w = lane_vis.shape[:2]
            info = np.zeros((h, top.shape[1], 3), dtype=np.uint8)

            lines = [
                f"FSM: {decision['state']}  mode={decision['mode']}",
                f"note: {decision['note']}",
                f"angle={angle:+6.1f}  speed={speed:5.1f}  cap={decision['speed_cap']:.1f}",
                f"lap={sensors['lap']}  cones={sensors['cone_count']}  lidar={sensors['lidar_min']:.2f}m",
                f"school_zone={decision.get('school_zone', False)}  lane_center={int(sensors['lane']['lane_center'])}",
            ]
            tl = sensors.get('tl_summary', {})
            lines.append(
                f"TL: present={tl.get('present')} big={tl.get('biggest')} h={tl.get('biggest_box_h')} arrow={tl.get('has_arrow')}"
            )
            yt = sensors.get('yolo_targets', {})
            p = yt.get('person', {});  v = yt.get('vehicle', {})
            lines.append(
                f"PED: {p.get('present')} d={p.get('estimated_dist'):.1f}m  VEH: {v.get('present')} d={v.get('estimated_dist'):.1f}m"
            )
            for i, t in enumerate(lines):
                cv2.putText(info, t, (10, 22 + i * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            combined = np.vstack([top, info])
            cv2.imwrite(DEBUG_PATH, combined)
        except Exception as e:
            self.get_logger().warn(f'save_debug failed: {e}')

    #=========================================================================
    # 메인 루프
    #=========================================================================
    def main_loop(self):
        self.get_logger().info('===== START DRIVING =====')
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)
            if self.image is None:
                continue

            frame = cv2.resize(self.image, (PROC_W, PROC_H))

            # ① 인지
            sensors = self.perceive(frame)

            # ② 판단
            decision = self.fsm.update(sensors)

            # ③ 제어
            angle, speed = self.control(decision, sensors)
            self.drive(angle, speed)

            # 디버그 (3 Hz 정도)
            self._loop_tick += 1
            if self._loop_tick % 5 == 0:
                self.save_debug(sensors, decision, angle, speed)

            if self._loop_tick % 30 == 0:
                self.get_logger().info(
                    f"[{decision['state']}] mode={decision['mode']} "
                    f"speed={speed:.1f} angle={angle:+.1f} "
                    f"lap={sensors['lap']} cones={sensors['cone_count']} "
                    f"lidar={sensors['lidar_min']:.2f} | {decision['note']}"
                )


def main(args=None):
    rclpy.init(args=args)
    node = TrackDriverNode()
    try:
        node.main_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.drive(angle=0.0, speed=0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
