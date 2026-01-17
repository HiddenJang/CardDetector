import cv2
from ultralytics import YOLO

model = YOLO('yolov8m.pt')

results = model.train(data='yolov8_dataset/data.yaml', epochs=20, imgsz=512)