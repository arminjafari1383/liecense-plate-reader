import os
import random
import shutil

src = "Iranis"
dst = "small_dataset"

n = 50

for cls in os.listdir(src):
    csrc = os.path.join(src, cls)

    if not os.path.isdir(csrc):
        continue

    cdst = os.path.join(dst, cls)
    os.makedirs(cdst, exist_ok=True)

    imgs = os.listdir(csrc)
    random.shuffle(imgs)

    for img in imgs[:n]:
        shutil.copy(
            os.path.join(csrc, img),
            os.path.join(cdst, img)
        )

print("تمام شد")