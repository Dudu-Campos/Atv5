
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import supervision as sv

import pandas as pd
# 1. Import the backend selector
import matplotlib
# 2. Set the backend to 'Agg'
matplotlib.use('Agg')
# 3. Now, safely import pyplot
import matplotlib.pyplot as plt


models = ["yolov3u.pt","yolov8n.pt","yolov8s.pt","yolov8m.pt","yolov8l.pt","yolov8x.pt"]
for single_model in models:
    model = YOLO(model=single_model)
    results = model.train(data="/srv12t/educampos/Atv5/trafic_data/data_1.yaml",
                            hsv_h=0.3,
                            hsv_s=0.4,
                            hsv_v=0.5,
                            translate=0.2,
                            scale=0.2,
                            fliplr=0.2,
                            mosaic=0.2,
                            erasing=0.2,
                            auto_augment=None,
                            epochs=100,
                            imgsz=640,
                            save = True)

for single_model in models:
    model = YOLO(model=single_model)
    results = model.train(data="/srv12t/educampos/Atv5/trafic_data/data_1.yaml",
                            hsv_h=0.0,
                            hsv_s=0.0,
                            hsv_v=0.0,
                            translate=0.0,
                            scale=0.0,
                            fliplr=0.0,
                            mosaic=0.0,
                            erasing=0.0,
                            auto_augment=None,
                            epochs=100,
                            imgsz=640,
                            save = True)
