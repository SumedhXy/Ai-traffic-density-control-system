import cv2
import torch
from ultralytics import YOLO
import os
import time
import csv
from datetime import datetime

# 1. Setup Model (YOLO11)
try:
    model = YOLO("yolo11n.pt").to('cuda')
    print("✅ YOLOv11 Loaded on GPU")
except Exception as e:
    print(f"⚠️ GPU not detected, using CPU: {e}")
    model = YOLO("yolo11n.pt")

# 2. Reference Logic (Weighted Density)
VEHICLE_WEIGHTS = {2: 2, 3: 1, 5: 4, 7: 4} 
MIN_GREEN = 10
MAX_GREEN = 60

def run_smart_traffic(video_source, mode_name):
    # Check if file exists (only for video strings, skip for webcam 0)
    if isinstance(video_source, str) and not os.path.exists(video_source):
        print(f"❌ Error: {video_source} not found.")
        return

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"❌ Error: Could not start video source {video_source}")
        return

    print(f"🚀 Running {mode_name} Scenario... (Press 'q' or 'Esc' to STOP)")

    start_time = time.time()
    peak_weighted_score = 0
    total_frames = 0

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break

            # Slow down only for file playback to make it viewable; keep live cam fast
            if isinstance(video_source, str):
                time.sleep(0.03) 
            
            total_frames += 1
            frame = cv2.resize(frame, (1280, 720))

            # 3. Define Waiting Zone (ROI)
            zx1, zy1, zx2, zy2 = 400, 350, 880, 650
            cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (255, 255, 0), 2)

            # 4. RUN INFERENCE
            results = model.predict(frame, classes=[2, 3, 5, 7], device='cuda', verbose=False, conf=0.3)[0]
            
            current_weighted_score = 0
            v_counts = {2: 0, 3: 0, 5: 0, 7: 0} 
            emergency_detected = False

            if results.boxes:
                for box in results.boxes:
                    coords = box.xyxy.cpu().numpy().flatten()
                    x1, y1, x2, y2 = coords
                    cls = int(box.cls.cpu().numpy())
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                    if zx1 < cx < zx2 and zy1 < cy < zy2:
                        weight = VEHICLE_WEIGHTS.get(cls, 1)
                        current_weighted_score += weight
                        v_counts[cls] += 1
                        
                        if mode_name == "EMERGENCY" and (cls == 5 or cls == 7):
                            emergency_detected = True
                        
                        cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)

            if current_weighted_score > peak_weighted_score:
                peak_weighted_score = current_weighted_score

            # 5. DYNAMIC SIGNAL LOGIC
            suggested_green = MIN_GREEN + (current_weighted_score * 2)
            suggested_green = max(MIN_GREEN, min(suggested_green, MAX_GREEN))

            sig_color = (0, 0, 255) # Red
            status_msg = "SIGNAL: RED"

            if emergency_detected:
                sig_color, status_msg = (255, 0, 0), "🚨 EMERGENCY PRIORITY: GREEN 🚨"
                suggested_green = 99
            elif current_weighted_score > 12:
                sig_color, status_msg = (0, 255, 0), "🔥 HIGH DENSITY: EXTEND GREEN"
            elif current_weighted_score > 4:
                sig_color, status_msg = (0, 165, 255), "⚡ MODERATE: NORMAL CYCLE"
            else:
                status_msg = "❄️ LOW DENSITY: MIN GREEN"

            # 6. DASHBOARD UI
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (1280, 100), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

            cv2.putText(frame, f"MODE: {mode_name}", (30, 45), 2, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, status_msg, (400, 45), 2, 0.9, sig_color, 2)
            cv2.putText(frame, f"DENSITY SCORE: {current_weighted_score}", (30, 150), 2, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"TIMER: {suggested_green}s", (30, 200), 2, 0.8, (0, 255, 255), 2)
            cv2.circle(frame, (1200, 50), 35, sig_color, -1)

            display_frame = cv2.addWeighted(results.plot(), 0.6, frame, 0.4, 0)
            cv2.imshow("SMART TRAFFIC AI - DASHBOARD", display_frame)

            # STOP FEATURE: 'q' or 'Esc' (27)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                print("🛑 Interrupted by User.")
                break
    finally:
        # CRITICAL: Close camera and windows properly
        cap.release()
        cv2.destroyAllWindows()
        print("📷 Camera/Video source released.")

    # 7. LOGGING DATA
    duration = round(time.time() - start_time, 2)
    report_file = "traffic_reports.csv"
    file_exists = os.path.isfile(report_file)
    with open(report_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Scenario", "Peak_Density", "Duration_Sec"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), mode_name, peak_weighted_score, duration])
    
    print(f"\n--- SESSION SUMMARY ---")
    print(f"⏱️ Duration: {duration}s | 🚗 Peak Density: {peak_weighted_score}")
    print(f"📂 Report: {report_file}\n")

if __name__ == "__main__":
    while True:
        print("\n--- AI TRAFFIC SYSTEM SELECTOR ---")
        print("1. Normal Flow (normal_traffic.mp4)")
        print("2. Heavy Congestion (heavy_traffic.mp4)")
        print("3. Emergency Priority (emergency.mp4)")
        print("4. Live Dash Cam / Webcam")
        print("5. Exit Program")
        
        choice = input("\nEnter Choice (1-5): ")

        if choice == '1': run_smart_traffic("normal_traffic.mp4", "NORMAL")
        elif choice == '2': run_smart_traffic("heavy_traffic.mp4", "HEAVY")
        elif choice == '3': run_smart_traffic("emergency.mp4", "EMERGENCY")
        elif choice == '4': run_smart_traffic(0, "LIVE_DASH_CAM")
        elif choice == '5': 
            print("👋 Exiting system. Good luck with the Hackathon!")
            break
        else:
            print("❌ Invalid Choice.")