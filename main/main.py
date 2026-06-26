import cv2
from paddleocr import PaddleOCR
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

os.makedirs("output", exist_ok=True)


# =========================
# INIT OCR
# =========================
ocr = PaddleOCR(
    use_textline_orientation=True,
    lang='en'
)


# =========================
# LOAD IMAGE
# =========================
img = cv2.imread("images/chars/11.jpg")

if img is None:
    print("Image not found")
    exit()

cv2.imwrite("output/input.png", img)


# =========================
# OCR RUN (NO SEGMENTATION!)
# =========================
logging.info("Running PaddleOCR...")

result = ocr.ocr(img, cls=True)


# =========================
# PARSE RESULT
# =========================
plate_text = ""

for line in result[0]:

    box = line[0]
    text = line[1][0]
    conf = line[1][1]

    logging.info(f"Detected: {text} | Conf: {conf:.2f}")

    plate_text += text


# =========================
# FINAL OUTPUT
# =========================
print("\n===================")
print("PLATE :", plate_text)
print("===================\n")