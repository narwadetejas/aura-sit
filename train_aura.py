from ultralytics import YOLO
import os

# 1. Load the "Pose" version of YOLOv8 (Best for skeletons)
model = YOLO('yolov8n-pose.pt') 

# 2. Start the Training
# We point to the data.yaml inside your renamed 'dataset' folder
model.train(
    data='dataset/data.yaml', 
    epochs=50,       # 50 rounds is plenty for a simple Good/Bad posture check
    imgsz=640,      # Standard image size
    device='cpu',    # Using CPU for now (standard for most Ubuntu setups)
    project='aura_results', # Folder where your results will be saved
    name='posture_v1'
)

print("--- TRAINING COMPLETE ---")
print("Your model is saved at: aura_results/posture_v1/weights/best.pt")