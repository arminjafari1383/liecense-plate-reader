import cv2
import os
import numpy as np


def segment_characters(img, debug=True):

    os.makedirs("output/seg_debug", exist_ok=True)

    # =========================
    # 1. PREPROCESS (اصلی‌ترین بخش)
    # =========================
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # contrast boost (خیلی مهم برای پلاک)
    gray = cv2.equalizeHist(gray)

    blur = cv2.GaussianBlur(gray, (3,3), 0)

    # =========================
    # 2. OTSU instead of adaptive
    # =========================
    _, th = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # =========================
    # 3. MORPHOLOGY FIX (کلید حل مشکل تو)
    # =========================

    # جدا کردن حروف چسبیده
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    # کمی تقویت separation
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (1,3))
    th = cv2.morphologyEx(th, cv2.MORPH_DILATE, kernel2, iterations=1)

    if debug:
        cv2.imwrite("output/seg_debug/1_gray.png", gray)
        cv2.imwrite("output/seg_debug/2_thresh.png", th)

    # =========================
    # 4. FIND CONTOURS
    # =========================
    contours, _ = cv2.findContours(
        th,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    print("[DEBUG] contours:", len(contours))

    H, W = img.shape[:2]

    debug_img = img.copy()

    chars = []

    for c in contours:

        x, y, w, h = cv2.boundingRect(c)

        cv2.rectangle(debug_img, (x,y), (x+w,y+h), (0,255,0), 1)

        # =========================
        # FILTERS (اصلاح شده)
        # =========================

        if h < H * 0.4:
            continue

        if w < 5:
            continue

        if w > W * 0.3:
            continue

        char = th[y:y+h, x:x+w]

        chars.append((x, char))

    chars = sorted(chars, key=lambda t: t[0])

    result = [c for _, c in chars]

    if debug:
        cv2.imwrite("output/seg_debug/3_boxes.png", debug_img)
        print("[DEBUG] valid chars:", len(result))

    # =========================
    # FALLBACK (اگر هنوز 1 کانتور بود)
    # =========================
    if len(result) <= 1:

        print("[WARNING] fallback: stronger separation")

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1,1))
        th2 = cv2.erode(th, kernel, iterations=1)

        contours, _ = cv2.findContours(
            th2,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if h > H * 0.3:
                result.append(th2[y:y+h, x:x+w])

        result = sorted(result, key=lambda x: 0)

    return result