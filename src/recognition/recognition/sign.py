"""
어린이 보호구역 / 해제 표지 인식
================================
바닥에 도색된 노란 글자("어린이 보호구역" 또는 "해제") 를 색상 기반으로 검출한다.
정식 OCR 없이 작동하도록, 화면 하단부의 노란 글자 블롭의 면적과 개수를 가지고
"노란 문구가 도로 위에 보였다 → FSM 에서 토글"하는 방식으로 사용한다.

진입/해제 구분은 토글 카운트로 FSM 이 관리한다.
"""
import cv2
import numpy as np


# 도로면 노란 글자 — 차선 점선의 노랑보다 좀 더 진함
YELLOW_LO = (15, 130, 130)
YELLOW_HI = (35, 255, 255)

MIN_AREA      = 200      # 블롭 하나로 인정할 최소 면적 (320x240 기준)
ROI_TOP_FRAC  = 0.60     # 화면 하단 ROI 시작 비율
SIDE_CUT      = 0.18     # 좌/우 끝 (차선 노란 점선) 제외 비율


def detect_school_zone_text(frame):
    """화면 하단 노란 글자 블롭 검출.
       반환:
         detected: bool   — 노란 문구가 보였다고 판단되는지
         area:     int    — 검출 블롭 총 면적 (디버그용)
         vis:      ndarray — 시각화 (원본 위 박스 그림)
    """
    h, w = frame.shape[:2]
    roi_y = int(h * ROI_TOP_FRAC)
    roi = frame[roi_y:, :]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)

    # 가는 차선 점선 잡음 제거
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 좌/우 끝(차선 노란 점선 자리)은 제외
    side_cut = int(w * SIDE_CUT)
    mask[:, :side_cut] = 0
    mask[:, w - side_cut:] = 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]
    total_area = int(sum(cv2.contourArea(c) for c in big))
    # 글자 덩어리 2개 이상 OR 총 면적이 충분히 크면 텍스트가 있다고 판단
    detected = len(big) >= 2 or total_area > MIN_AREA * 3

    vis = frame.copy()
    if detected:
        for c in big:
            x, y, ww, hh = cv2.boundingRect(c)
            cv2.rectangle(vis, (x, y + roi_y), (x + ww, y + hh + roi_y),
                          (0, 255, 255), 2)
        cv2.putText(vis, f"SIGN area={total_area}",
                    (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return detected, total_area, vis
