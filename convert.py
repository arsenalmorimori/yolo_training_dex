from ultralytics import YOLO

model = YOLO("MODEL_NAME.pt")

# Export with optimizations for mobile
model.export(
    format="onnx",
    imgsz=320,        # smaller = faster (try 320 instead of 640)
    half=False,       # keep False for CPU mobile
    simplify=True,    # simplify graph
    opset=12          # better compatibility
)
