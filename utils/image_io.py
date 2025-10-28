import cv2, numpy as np
from PIL import Image

def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def resize_long(img_rgb, long_side=512):
    h, w = img_rgb.shape[:2]
    if max(h, w) <= long_side:
        return img_rgb
    if h >= w:
        new_h = long_side
        new_w = int(w * long_side / h)
    else:
        new_w = long_side
        new_h = int(h * long_side / w)
    out = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return out
