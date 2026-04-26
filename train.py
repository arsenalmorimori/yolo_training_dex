from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8s.pt")
    model.train(
        data="DATASET_FOLDER/data.yaml", #dataset downloaded from ROBOFLOW; Yolov8 format
        epochs=100,
        device=0,
        batch=2,
        imgsz=640,
        workers=0,
        cache=False
    )
