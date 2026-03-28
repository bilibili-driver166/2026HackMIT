from ultralytics import YOLO
model = YOLO(r"E:\yolov8n.pt")
model.train(data=r"D:\Downloads\VOCdevkit\VOC2023\t.yaml", epochs=3)
success = model.export(format="onnx")
