from ultralytics import YOLO

model = YOLO("runs/classify/train-2/weights/best.pt")

results = model("test.jpg")

for r in results:
    print(r.probs.top1)
    print(r.names)