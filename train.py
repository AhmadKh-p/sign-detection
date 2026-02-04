from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="dataset.yaml",
    epochs=200,
    imgsz=640,
    batch=16,
    device=0,
    patience=50,
    project="runs/detect",
    name="sign_yolo_colab"
)
