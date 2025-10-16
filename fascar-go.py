import os
import json
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

CONF_FILE = "conf.json"
FINISH_LINE_FILE = "finishline.json"
FINISH_PHOTOS_DIR = "finish_photos"
os.makedirs(FINISH_PHOTOS_DIR, exist_ok=True)

DEFAULT_CONF = {
    "camera_index": 9,
    "learning_rate": 0.0025,
    "morph_kernel_size": 3,
    "min_contour_area": 10000,
    "color_hues": {
        "white": 0,
        "light_grey": 0,
        "yellow": 30,
        "orange": 15
    },
    "hue_tolerance": 15,
    "sat_thresh": 30,
    "val_thresh": 100,
    "white_sat_max": 80,
    "white_val_min": 200,
    "grey_val_min": 150,
    "overlay_colors": {
        "white": [255, 255, 255],
        "light_grey": [180, 180, 180],
        "yellow": [0, 255, 255],
        "orange": [0, 165, 255]
    }
}

if os.path.exists(CONF_FILE):
    with open(CONF_FILE, "r") as f:
        print("Using existing conf.json")
        conf = json.load(f)
else:
    conf = DEFAULT_CONF
    with open(CONF_FILE, "w") as f:
        print("Creating new conf.json")
        json.dump(conf, f, indent=4)

if os.path.exists(FINISH_LINE_FILE):
    with open(FINISH_LINE_FILE, "r") as f:
        print("Using existing finishline.json")
        finish_data = json.load(f)
        finish_line_points: List[Tuple[int, int]] = [tuple(pt) for pt in finish_data.get("points", [])]
        finish_side_click: Optional[Tuple[int, int]] = tuple(finish_data.get("side_click")) if finish_data.get("side_click") else None
        finish_side_set: bool = finish_data.get("side_set", False)
else:
    finish_line_points: List[Tuple[int, int]] = []
    finish_side_click: Optional[Tuple[int, int]] = None
    finish_side_set: bool = False

laps_by_color = {color: 0 for color in conf["color_hues"]}
crossed_color_flag = {color: False for color in conf["color_hues"]}

fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=80, detectShadows=True)


def save_finish_line() -> None:
    """Save finish line points and side click to JSON."""
    data = {
        "points": finish_line_points,
        "side_click": finish_side_click,
        "side_set": finish_side_set
    }
    with open(FINISH_LINE_FILE, "w") as f:
        print("Saving new finishline.json")
        json.dump(data, f, indent=4)


def mouse_callback(event, x, y, flags, param) -> None:
    """Mouse callback to set finish line and side."""
    global finish_line_points, finish_side_click, finish_side_set
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(finish_line_points) < 2:
            finish_line_points.append((x, y))
            save_finish_line()
        elif not finish_side_set:
            finish_side_click = (x, y)
            finish_side_set = True
            save_finish_line()


def draw_finish_line(frame: np.ndarray) -> None:
    """Draw the finish line and labels on the frame."""
    if finish_line_points:
        for point in finish_line_points:
            cv2.circle(frame, point, 5, (0, 0, 255), -1)
    if len(finish_line_points) < 2:
        return

    start_pt, end_pt = finish_line_points
    cv2.line(frame, start_pt, end_pt, (0, 0, 255), 2)

    if finish_side_set:
        dx, dy = end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]
        perp = np.array([-dy, dx], dtype=float)
        norm = np.linalg.norm(perp)
        perp = perp / norm * 50 if norm != 0 else np.array([0, 50])

        mid_x = (start_pt[0] + end_pt[0]) // 2
        mid_y = (start_pt[1] + end_pt[1]) // 2
        finish_pos = (int(mid_x + perp[0]), int(mid_y + perp[1]))
        # pre_finish_pos = (int(mid_x - perp[0]), int(mid_y - perp[1]))

        cv2.putText(frame, "FINISH", finish_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        # cv2.putText(frame, "PRE-FINISH", pre_finish_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


def segments_intersect(p1, p2, q1, q2) -> bool:
    """Check if two line segments intersect."""

    def ccw(a, b, c) -> bool:
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    return ccw(p1, q1, q2) != ccw(p2, q1, q2) and ccw(p1, p2, q1) != ccw(p1, p2, q2)


def contour_crosses_line(contour_pts: np.ndarray, line_start, line_end) -> bool:
    """Check if a contour intersects a given line segment."""
    for i in range(len(contour_pts)):
        p1 = tuple(contour_pts[i])
        p2 = tuple(contour_pts[(i + 1) % len(contour_pts)])
        if segments_intersect(p1, p2, line_start, line_end):
            return True
    return False


def detect_color(median_hsv: np.ndarray) -> Optional[str]:
    """Detect car color from median HSV value."""
    h, s, v = median_hsv
    for color_name, nominal_hue in conf["color_hues"].items():
        if color_name not in {"white", "light_grey"}:
            if abs(int(h) - nominal_hue) <= conf["hue_tolerance"] and s >= conf["sat_thresh"] and v >= conf["val_thresh"]:
                return color_name
    if s <= conf["white_sat_max"]:
        if v >= conf["white_val_min"] and (h < 15 or h > 35):
            return "white"
        elif v >= conf["grey_val_min"] and (h < 15 or h > 35):
            return "light_grey"
    return None


def get_moving_objects(frame: np.ndarray):
    """Detect moving objects and return contours, centroids, HSV, and color name."""
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    fgmask = fgbg.apply(blurred, learningRate=conf["learning_rate"])
    _, fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    morph_kernel = np.ones((conf["morph_kernel_size"], conf["morph_kernel_size"]), np.uint8)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, morph_kernel)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    moving_objects = []

    for cnt in contours:
        if cv2.contourArea(cnt) < conf["min_contour_area"]:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        patch = hsv_frame[y:y + h, x:x + w]
        if patch.size == 0:
            continue
        median_hsv = np.median(patch.reshape(-1, 3), axis=0).astype(int)
        color_name = detect_color(median_hsv)
        if color_name:
            cx, cy = x + w // 2, y + h // 2
            moving_objects.append((cnt, (cx, cy), median_hsv, color_name))
    return moving_objects


def reset_background_and_laps():
    """Reset background subtractor and lap counters."""
    global fgbg, laps_by_color, crossed_color_flag
    fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=80, detectShadows=True)
    for color in laps_by_color:
        laps_by_color[color] = 0
        crossed_color_flag[color] = False
    print("Background reset and laps cleared.")


def main():
    cap = cv2.VideoCapture(conf["camera_index"])
    if not cap.isOpened():
        print("Cannot open camera")
        return

    cv2.namedWindow("Race Tracker")
    cv2.setMouseCallback("Race Tracker", mouse_callback)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_display = frame.copy()
        draw_finish_line(frame_display)
        moving_objects = get_moving_objects(frame)

        line_start, line_end = (finish_line_points[0], finish_line_points[1]) if len(finish_line_points) == 2 else (None, None)

        for cnt, centroid, median_hsv, color_name in moving_objects:
            if line_start and contour_crosses_line(cnt.reshape(-1, 2), line_start, line_end):
                if not crossed_color_flag[color_name]:
                    laps_by_color[color_name] += 1
                    crossed_color_flag[color_name] = True
                    timestamp = datetime.now().strftime("%H-%M-%S")
                    cv2.imwrite(f"{FINISH_PHOTOS_DIR}/{timestamp}_{color_name}.png", frame)
                    print(f"{datetime.now().strftime('%H:%M:%S')} - {color_name} car completed lap {laps_by_color[color_name] - 1}")
            else:
                crossed_color_flag[color_name] = False

            x, y, w, h = cv2.boundingRect(cnt)
            bgr_color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[median_hsv]]), cv2.COLOR_HSV2BGR)[0][0])
            cv2.rectangle(frame_display, (x, y), (x + w, y + h), bgr_color, 2)
            cv2.circle(frame_display, centroid, 4, (0, 0, 255), -1)
            cv2.putText(frame_display, f"{color_name} L{laps_by_color[color_name]}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.rectangle(frame_display, (x, y - 15), (x + 20, y - 5), bgr_color, -1)

        # Draw lap counts
        for idx, color in enumerate(conf["color_hues"]):
            color_bgr = tuple(conf["overlay_colors"][color])
            cv2.putText(frame_display, f"{color}: {max(0, laps_by_color[color]-1)}",
                        (10, 20 + idx * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)

        cv2.imshow("Race Tracker", frame_display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            reset_background_and_laps()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("Press 'q' to quit.")
    print("Press 'r' to reset lap count to 0")
    main()
