from ultralytics import YOLO
model = YOLO("models/cup_best_v3.pt")
print(model.names)