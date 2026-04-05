import cv2
from ultralytics import YOLO
import collections

# 1. Load your CUSTOM trained "Brain" (The path from your training log)
MODEL_PATH = "/home/t9ja5/projects/runs/pose/aura_results/posture_v1/weights/best.pt"
model = YOLO(MODEL_PATH) 

# 2. Setup the Percentage Buffer (Last 30 frames)
# At 30 FPS, this is a 1-second "memory"
history = collections.deque(maxlen=30)

cap = cv2.VideoCapture(0)

print("Aura-Sit Engine Live. Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success: 
        break

    # Run inference with a confidence threshold
    # conf=0.5 prevents the model from "guessing" when you aren't in frame
    results = model(frame, verbose=False, conf=0.3)
    
    current_status = 0
    for r in results:
        if len(r.boxes.cls) > 0:
            # According to your YAML: 0='Bad', 1='Good'
            # We take the class of the first person detected
            current_status = int(r.boxes.cls[0])
    
    history.append(current_status)
    
    # Calculate Live Posture Percentage
    score = (sum(history) / len(history)) * 100 if len(history) > 0 else 0
    
    # UI Color Logic: Green for 70%+, Red for Slouching
    color = (0, 255, 0) if score > 70 else (0, 0, 255)
    
    # Draw the skeleton points (Very important for visual demo!)
    annotated_frame = results[0].plot()
    
    # Display the percentage on the annotated frame
    cv2.putText(annotated_frame, f"Posture Quality: {int(score)}%", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    
    cv2.imshow("Aura-Sit Dashboard", annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()