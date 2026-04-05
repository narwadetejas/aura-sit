so kasa use karaicha project la:
1. virtual env create : python3 -m venv venv
2. source venv/bin/activate
3. python3 aura_engine_v2.py

before executing 3rd step of aura_engine_v2.py you must confir =m myour camera source
if its using mobile thenindtall droid camera and enter IP_URL in code else in cv2.videoCapture(0) to use laptop camera

engine.py --> onlyy posture
aura_engine_v2.py --> for blink and posture both

dataset folder contains 1200 dataset of posture images by which we trained our aura-sit custom machine learning model 
dataset/train/labels --> contains labels for posture images in YOLO format
dataset/train/images --> contains posture images

