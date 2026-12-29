import cv2
import numpy as np
import pandas as pd
from collections import defaultdict
import os
from datetime import datetime

# Project directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

excel_path = os.path.join(OUTPUT_DIR, "blind_spot_report.xlsx")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize video capture
video_path = os.path.join(DATA_DIR, "slownew025.mp4")
cap = cv2.VideoCapture(video_path)

# Get video properties
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = int(cap.get(cv2.CAP_PROP_FPS))
out = cv2.VideoWriter(os.path.join(OUTPUT_DIR, "tracked_output.mp4"),
                      cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

# Initialize CSRT tracker for main vehicle
tracker = cv2.TrackerCSRT_create()
selected_bbox = None

# Vehicle tracking and logging
vehicle_id = 0
tracked_vehicles = defaultdict(dict)
blind_spot_entries = set()
all_vehicle_data = defaultdict(lambda: {
    'is_bike': False,
    'frames_in_blind_spot': 0,
    'blind_spot_type': set(),
    'entry_frame': None,  # <- NEW
    'exit_timestamp': None
})
main_vehicle_id = "MAIN"

# Background subtractor
bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=16, detectShadows=False)

# Visualization parameters
size_multiplier = 2
entry_counter_pos = (20, 40)
triangle_alpha = 0.3

# Direction detection
direction_memory_frames = 4
stable_direction = None
direction_counter = 0
previous_x = None

def get_blind_spot_triangles(bbox, moving_left):
    x, y, w, h = bbox
    right_x = x + w
    left_x = x

    if moving_left:
        triangle1 = np.array([[left_x, y], [left_x, y - int(0.36 * w)], [left_x + int(w), y - int(0.36 * w)]], np.int32)
        triangle2 = np.array([[left_x, y + h], [left_x, y + h + int(0.29 * w)], [left_x + int(w), y + h + int(0.29 * w)]], np.int32)
    else:
        triangle1 = np.array([[right_x, y], [right_x, y - int(0.36 * w)], [right_x - int(w), y - int(0.36 * w)]], np.int32)
        triangle2 = np.array([[right_x, y + h], [right_x, y + h + int(0.29 * w)], [right_x - int(w), y + h + int(0.29 * w)]], np.int32)

    return [triangle1, triangle2]

def point_in_polygon(point, polygon):
    return cv2.pointPolygonTest(polygon, point, measureDist=False) >= 0

# Select main vehicle ROI
ret, first_frame = cap.read()
if not ret:
    print("Failed to read video.")
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    exit()

selected_bbox = cv2.selectROI("Select Main Vehicle", first_frame, fromCenter=False, showCrosshair=True)
cv2.destroyWindow("Select Main Vehicle")
tracker.init(first_frame, selected_bbox)

bike_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    main_success, main_bbox = tracker.update(frame)
    x, y, w, h = [int(v) for v in main_bbox] if main_success else (0, 0, 0, 0)

    if previous_x is not None:
        moving_now_left = x < previous_x
        if stable_direction is None:
            stable_direction = moving_now_left
            direction_counter = direction_memory_frames
        elif moving_now_left == stable_direction:
            direction_counter = direction_memory_frames
        else:
            direction_counter -= 1
            if direction_counter <= 0:
                stable_direction = moving_now_left
                direction_counter = direction_memory_frames
        moving_left = stable_direction
    else:
        moving_left = False
        stable_direction = None

    previous_x = x

    fg_mask = bg_subtractor.apply(frame)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, bike_kernel)
    _, thresh = cv2.threshold(fg_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    current_vehicles = {}
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 100:
            continue
        x_veh, y_veh, w_veh, h_veh = cv2.boundingRect(contour)
        aspect_ratio = float(w_veh) / h_veh
        centroid = (int(x_veh + w_veh / 2), int(y_veh + h_veh / 2))
        is_bike = area < 300 and (aspect_ratio > 2.5 or aspect_ratio < 0.4)

        matched_id = None
        min_dist = float('inf')
        for vid, data in tracked_vehicles.items():
            if 'centroid' in data:
                dist = np.linalg.norm(np.array(centroid) - np.array(data['centroid']))
                max_allowed_dist = 30 if is_bike else 50
                if dist < max_allowed_dist and dist < min_dist:
                    min_dist = dist
                    matched_id = vid

        if matched_id is None:
            vehicle_id += 1
            matched_id = vehicle_id

        current_vehicles[matched_id] = {
            'bbox': (x_veh, y_veh, w_veh, h_veh),
            'centroid': centroid,
            'counted': tracked_vehicles.get(matched_id, {}).get('counted', False),
            'is_bike': is_bike,
            'frames_in_blind_spot': tracked_vehicles.get(matched_id, {}).get('frames_in_blind_spot', 0)
        }

        color = (200, 0, 200) if is_bike else (255, 0, 0)
        cv2.rectangle(frame, (x_veh, y_veh), (x_veh + w_veh, y_veh + h_veh), color, 1)
        label = f"B{matched_id}" if is_bike else f"C{matched_id}"
        cv2.putText(frame, label, (x_veh, y_veh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    tracked_vehicles = current_vehicles

    if main_success:
        blind_spot_triangles = get_blind_spot_triangles((x, y, w, h), moving_left)

        for vid, data in tracked_vehicles.items():
            entered_spots = []
            for idx, triangle in enumerate(blind_spot_triangles):
                if point_in_polygon(data['centroid'], triangle):
                    if moving_left:
                        spot = "Right" if idx == 0 else "Left"
                    else:
                        spot = "Left" if idx == 0 else "Right"
                    entered_spots.append(spot)

            if entered_spots:
                tracked_vehicles[vid]['frames_in_blind_spot'] += 1
                all_vehicle_data[vid]['frames_in_blind_spot'] = tracked_vehicles[vid]['frames_in_blind_spot']
                all_vehicle_data[vid]['is_bike'] = data['is_bike']
                all_vehicle_data[vid]['blind_spot_type'].update(entered_spots)

                # Record the entry frame
                if all_vehicle_data[vid]['entry_frame'] is None:
                    all_vehicle_data[vid]['entry_frame'] = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                if not tracked_vehicles[vid]['counted']:
                    tracked_vehicles[vid]['counted'] = True
                    blind_spot_entries.add(vid)
                    cv2.putText(frame, "BLIND SPOT!", (data['centroid'][0] - 30, data['centroid'][1] - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                if tracked_vehicles[vid]['frames_in_blind_spot'] > 0:
                    if all_vehicle_data[vid]['exit_timestamp'] is None:
                        all_vehicle_data[vid]['exit_timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for triangle in blind_spot_triangles:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [triangle], (0, 0, 255))
            cv2.addWeighted(overlay, triangle_alpha, frame, 1 - triangle_alpha, 0, frame)
            cv2.polylines(frame, [triangle], isClosed=True, color=(0, 0, 255), thickness=2)

        direction_text = "Moving LEFT" if moving_left else "Moving RIGHT"
        cv2.putText(frame, direction_text, (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Blind Spot Entries: {len(blind_spot_entries)}", entry_counter_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    if main_success:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    out.write(frame)
    cv2.imshow("Blind Spot Monitoring", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # Press Q or ESC to stop tracking
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# Export to Excel
# Export to Excel
output_data = []
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

for vid in sorted(blind_spot_entries):
    data = all_vehicle_data[vid]
    seconds_in_spot = round(data['frames_in_blind_spot'] / fps, 2)
    entry_time_in_video = round(data['entry_frame'] / fps, 2) if data['entry_frame'] else "N/A"
    spot_type = ", ".join(sorted(data['blind_spot_type']))
    exit_time = data['exit_timestamp'] if data['exit_timestamp'] else "N/A"

    output_data.append({
        "Vehicle ID": vid,
        "Time in Blind Spot (s)": seconds_in_spot,
        "Blind Spot Area(s)": spot_type,
        "Entry Time in Video (s)": entry_time_in_video,
        "Entry Timestamp": timestamp,
        "Exit Timestamp": exit_time
    })

new_df = pd.DataFrame(output_data)

# Overwrite Excel file with latest run's data
new_df.to_excel(excel_path, index=False)

print(f"\nReport updated: {excel_path}")
