
import cv2
from ultralytics import YOLO
import collections
import mediapipe
from math import sqrt
import numpy
import time


# --- CONFIGURATION ---
IP_URL = "http://10.95.72.52:4747/video"
MODEL_PATH = "/home/t9ja5/projects/runs/pose/aura_results/posture_v1/weights/best.pt"

# --- BLINK VARIABLES ---
COUNTER = 0
TOTAL_BLINKS = 0
FONT = cv2.FONT_HERSHEY_SIMPLEX
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# --- POSTURE VARIABLES ---
history = collections.deque(maxlen=30)
start_time = time.time()

# --- INITIALIZE MODELS ---
model = YOLO(MODEL_PATH)
mediapipe_face_mesh = mediapipe.solutions.face_mesh
face_mesh = mediapipe_face_mesh.FaceMesh(
    max_num_faces=1, 
    min_detection_confidence=0.6, 
    min_tracking_confidence=0.7
)

video_capture = cv2.VideoCapture(IP_URL)

# --- HELPER FUNCTIONS (KEEPING EXACTLY AS PROVIDED) ---
def landmarksDetection(image, results, draw=False):
    image_height, image_width = image.shape[:2]
    mesh_coordinates = [(int(point.x * image_width), int(point.y * image_height)) for point in results.multi_face_landmarks[0].landmark]
    if draw:
        [cv2.circle(image, i, 2, (0, 255, 0), -1) for i in mesh_coordinates]
    return mesh_coordinates

def euclaideanDistance(point, point1):
    x, y = point
    x1, y1 = point1
    distance = sqrt((x1 - x)**2 + (y1 - y)**2)
    return distance

def blinkRatio(image, landmarks, right_indices, left_indices):
    right_eye_landmark1 = landmarks[right_indices[0]]
    right_eye_landmark2 = landmarks[right_indices[8]]
    right_eye_landmark3 = landmarks[right_indices[12]]
    right_eye_landmark4 = landmarks[right_indices[4]]

    left_eye_landmark1 = landmarks[left_indices[0]]
    left_eye_landmark2 = landmarks[left_indices[8]]
    left_eye_landmark3 = landmarks[left_indices[12]]
    left_eye_landmark4 = landmarks[left_indices[4]]

    right_eye_horizontal_distance = euclaideanDistance(right_eye_landmark1, right_eye_landmark2)
    right_eye_vertical_distance = euclaideanDistance(right_eye_landmark3, right_eye_landmark4)
    left_eye_vertical_distance = euclaideanDistance(left_eye_landmark3, left_eye_landmark4)
    left_eye_horizobtal_distance = euclaideanDistance(left_eye_landmark1, left_eye_landmark2)

    right_eye_ratio = right_eye_horizontal_distance / right_eye_vertical_distance
    left_eye_ratio = left_eye_horizobtal_distance / left_eye_vertical_distance
    eyes_ratio = (right_eye_ratio + left_eye_ratio) / 2
    return eyes_ratio

print("Aura-Sit Engine Live. Press ESC to exit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # 1. PRE-PROCESSING (Using the 1.5x resize for better accuracy as requested)
    frame = cv2.resize(frame, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    frame_height, frame_width = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 2. POSTURE DETECTION (YOLO)
    yolo_results = model(frame, verbose=False, conf=0.3)
    current_status = 0
    for r in yolo_results:
        if len(r.boxes.cls) > 0:
            current_status = int(r.boxes.cls[0])
    
    history.append(current_status)
    score = (sum(history) / len(history)) * 100 if len(history) > 0 else 0
    
    # Posture Color Logic
    posture_color = (0, 255, 0) if score > 70 else (0, 0, 255)
    
    # Apply YOLO skeletons to the frame
    frame = yolo_results[0].plot()

    # 3. BLINK DETECTION (MediaPipe)
    results = face_mesh.process(rgb_frame)
    if results.multi_face_landmarks:
        mesh_coordinatess = landmarksDetection(frame, results, True)
        eyes_ratio = blinkRatio(frame, mesh_coordinatess, RIGHT_EYE, LEFT_EYE)

        # Blink logic
        if eyes_ratio > 3:
            COUNTER += 1
        else:
            if COUNTER > 4:
                TOTAL_BLINKS += 1
                COUNTER = 0

    # 4. CALCULATE STATS
    elapsed_time = (time.time() - start_time) / 60
    bpm = int(TOTAL_BLINKS / elapsed_time) if elapsed_time > 0 else 0

    # 5. UI DASHBOARD OVERLAY
    # Posture Dashboard
    cv2.putText(frame, f"Posture Quality: {int(score)}%", (50, 50), FONT, 1, posture_color, 3)
    
    # Blink Dashboard (Shakir's Style)
    cv2.rectangle(frame, (20, 120), (350, 210), (0, 0, 0), -1)
    cv2.putText(frame, f'Total Blinks: {TOTAL_BLINKS}', (30, 150), FONT, 1, (0, 255, 0), 2)
    cv2.putText(frame, f'BPM: {bpm}', (30, 190), FONT, 1, (255, 255, 0), 2)

    # Eye Strain Warning
    if bpm < 8 and elapsed_time > 0.5:
        cv2.putText(frame, "BLINK MORE! EYE STRAIN", (int(frame_width/4), 100), FONT, 1, (0, 0, 255), 3)

    cv2.imshow('Aura-Sit Pro Dashboard', frame)
    
    # ESC key (27) or 'q' to break
    key = cv2.waitKey(1)
    if key == 27 or key == ord('q'):
        break

cv2.destroyAllWindows()
video_capture.release()

