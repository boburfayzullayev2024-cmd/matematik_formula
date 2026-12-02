"""OpenCV image preprocessing for mathematical formula images."""

import cv2
import numpy as np


def preprocess_image(image_bytes: bytes) -> bytes:
    """Decode an image, enhance formula contrast, and return a PNG."""
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Rasmni o'qib bo'lmadi. JPG, JPEG yoki PNG fayl tanlang.")

    height, width = image.shape[:2]
    largest_side = max(height, width)
    if largest_side < 1000:
        scale = min(2.0, 1000.0 / largest_side)
    elif largest_side > 2400:
        scale = 2400.0 / largest_side
    else:
        scale = 1.0

    if scale != 1.0:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    shortest_side = min(enhanced.shape[:2])
    block_size = min(31, shortest_side if shortest_side % 2 else shortest_side - 1)
    block_size = max(3, block_size)
    processed = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        11,
    )

    success, png = cv2.imencode(".png", processed)
    if not success:
        raise RuntimeError("Qayta ishlangan rasmni PNG formatida saqlab bo'lmadi.")
    return png.tobytes()
