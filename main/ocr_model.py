from ultralytics import YOLO
import numpy as np


class OCRModel:

    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def predict(self, image, debug=False):

        results = self.model(image, verbose=False)[0]

        # =========================
        # 1. classification model
        # =========================
        if results.probs is not None:

            probs = results.probs.data.cpu().numpy()
            top1 = int(results.probs.top1)
            top1_conf = float(probs[top1])

            # top-3 برای دیباگ مهم
            top3_idx = np.argsort(probs)[-3:][::-1]

            if debug:
                print("\n[OCR DEBUG]")
                print("Top1:", self.model.names[top1], top1_conf)

                print("Top3:")
                for i in top3_idx:
                    print(f"  {self.model.names[i]} -> {probs[i]:.3f}")

            return self.model.names[top1], top1_conf

        # =========================
        # 2. fallback (if detection model)
        # =========================
        if results.boxes is not None and len(results.boxes) > 0:

            best = results.boxes[0]

            cls_id = int(best.cls[0])
            conf = float(best.conf[0])

            if debug:
                print("\n[OCR DEBUG - DETECTION]")
                print("Class:", self.model.names[cls_id])
                print("Confidence:", conf)

            return self.model.names[cls_id], conf

        return "?", 0.0