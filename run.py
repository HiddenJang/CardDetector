import cv2
from ultralytics import YOLO

model = YOLO('best.pt').to('cpu')   #cpu/cuda
cap = cv2.VideoCapture(0)  # веб-камера  'test_video.mp4'

i = 0
while True:
    i += 1 
    if i % 10 != 0:
        continue
    
    ret, frame = cap.read()
    results = model.predict(frame)
    annotated_frame = results[0].plot()  # рисуем bbox'ы
    # cv2.imwrite(f'{i}.png', annotated_frame)
    cv2.imshow("YOLOv8", annotated_frame)
    if cv2.waitKey(1) == 27:  # ESC to exit
        break

