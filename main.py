from ultralytics import YOLO
import cv2
import numpy as np

# 1. Load a better model (s = small, m = medium)
# 's' is a good balance between speed and accuracy.
model = YOLO("yolov8s.pt") 

cap = cv2.VideoCapture("traffic.mp4")

# Variables
history = []
frame_count = 0
ambulance_lane = -1
green_lane = 0

def draw_ui(frame, counts, densities, green_idx, ambulance_idx):
    h, w, _ = frame.shape
    # Draw Grid
    cv2.line(frame, (w//2, 0), (w//2, h), (255, 255, 255), 2)
    cv2.line(frame, (0, h//2), (w, h//2), (255, 255, 255), 2)

    lane_names = ["Lane 1 (TL)", "Lane 2 (TR)", "Lane 3 (BL)", "Lane 4 (BR)"]
    positions = [(10, 30), (w//2 + 10, 30), (10, h//2 + 30), (w//2 + 10, h//2 + 30)]

    for i in range(4):
        # Draw Text Background
        x, y = positions[i]
        cv2.rectangle(frame, (x, y - 20), (x + 220, y + 60), (0, 0, 0), -1)
        
        # Text
        cv2.putText(frame, lane_names[i], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Count: {counts[i]}", (x, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Density: {densities[i]:.1f}%", (x, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Draw Traffic Light Indicator
        center_x = x + 180
        center_y = y + 20
        color = (0, 0, 255) # Red
        if i == green_idx:
            color = (0, 255, 0) # Green
        if i == ambulance_idx:
            color = (0, 255, 255) # Yellow for Emergency
        
        cv2.circle(frame, (center_x, center_y), 12, color, -1)
        cv2.circle(frame, (center_x, center_y), 12, (255, 255, 255), 2)

    return frame

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    lane_area = (w // 2) * (h // 2)

    # ---------------------------------------------------------
    # 1. DETECTION (Key Fixes Here)
    # ---------------------------------------------------------
    
    # A. Increase resolution: imgsz=1280 (helps detect small cars)
    # B. Confidence threshold: conf=0.25 (lower it slightly to catch more objects)
    results = model(frame, imgsz=1280, conf=0.25, verbose=False)
    
    current_counts = [0, 0, 0, 0]
    current_areas = [0, 0, 0, 0]

    # Safe iteration over boxes
    if results and results[0].boxes:
        for box in results[0].boxes:
            # Get Class ID
            cls_id = int(box.cls.item())
            
            # Check for Vehicles: Car(2), Motorcycle(3), Bus(5), Truck(7)
            if cls_id in [2, 3, 5, 7]:
                # Get Coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                # Calculate Geometry
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                area = (x2 - x1) * (y2 - y1)

                # Determine Lane Index
                if cx < w//2 and cy < h//2:
                    idx = 0
                elif cx >= w//2 and cy < h//2:
                    idx = 1
                elif cx < w//2 and cy >= h//2:
                    idx = 2
                else:
                    idx = 3
                
                current_counts[idx] += 1
                current_areas[idx] += area

    # Calculate Density
    densities = [(a / lane_area) * 100 for a in current_areas]

    # ---------------------------------------------------------
    # 2. LOGIC
    # ---------------------------------------------------------
    history.append(densities)
    if len(history) > 10: history.pop(0)
    avg_densities = [sum(x)/len(x) for x in zip(*history)]

    key = cv2.waitKey(1) & 0xFF
    if key == ord('1'): ambulance_lane = 0
    elif key == ord('2'): ambulance_lane = 1
    elif key == ord('3'): ambulance_lane = 2
    elif key == ord('4'): ambulance_lane = 3
    elif key == ord('0'): ambulance_lane = -1
    elif key == 27: break

    frame_count += 1
    if frame_count % 15 == 0:
        if ambulance_lane != -1:
            green_lane = ambulance_lane
        else:
            green_lane = avg_densities.index(max(avg_densities))

    # ---------------------------------------------------------
    # 3. RENDER
    # ---------------------------------------------------------
    annotated_frame = results[0].plot() # Draws the boxes automatically
    final_frame = draw_ui(annotated_frame, current_counts, densities, green_lane, ambulance_lane)
    
    cv2.imshow("Improved Traffic System", final_frame)

cap.release()
cv2.destroyAllWindows()