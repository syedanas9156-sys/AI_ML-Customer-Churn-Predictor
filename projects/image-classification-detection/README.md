# Image Classification and Object Detection Demo

Python image-analysis demo using TensorFlow/Keras, OpenCV, Flask and the Ultralytics YOLO package.

## Features
- Upload an image in the browser
- Classify an image using an ImageNet-pretrained MobileNetV2 model
- Run YOLO object detection when the optional model package and weights are available
- Show class labels and confidence scores

## Run
```bash
python -m venv .venv
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5001.

On first classification, TensorFlow may download pretrained MobileNetV2 weights. For YOLO, install the optional Ultralytics package and provide a compatible weights file named `yolov8n.pt` in this folder.

## Limitations
The pretrained models are general-purpose demos. Results depend on image quality and model classes. Do not use for safety-critical identification.
