import cv2

def detect_plate(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edge = cv2.Canny(blur, 100, 200)

    contours, _ = cv2.findContours(edge, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    plates = []

    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        ratio = w / float(h)

        if ratio > 2 and w > 80 and h > 20:
            plates.append((x,y,w,h))

    if len(plates) == 0:
        return None

    x,y,w,h = max(plates, key=lambda x: x[2]*x[3])

    return img[y:y+h, x:x+w]