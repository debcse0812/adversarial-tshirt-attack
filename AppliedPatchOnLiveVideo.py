import cv2
import numpy as np
import time
from ultralytics import YOLO

# -------------------------------
# Load adversarial patch
# -------------------------------
PATCH_PATH = "adv_patch.jpg"
PATCH_ALPHA = 0.9   # how strong the patch is (0–1)

patch_img = cv2.imread(PATCH_PATH, cv2.IMREAD_UNCHANGED)
if patch_img is None:
    raise RuntimeError("Failed to load adversarial patch image")

def overlay_patch(image, patch, bbox):
    """
    Overlay adversarial patch on person chest region
    bbox = (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    # Chest area approx (upper 1/3 of bounding box)
    px = x1 + int(0.25 * w)
    py = y1 + int(0.25 * h)
    pw = int(0.5 * w)
    ph = int(0.3 * h)

    patch_resized = cv2.resize(patch, (pw, ph))

    roi = image[py:py+ph, px:px+pw]
    blended = cv2.addWeighted(roi, 1 - PATCH_ALPHA, patch_resized, PATCH_ALPHA, 0)

    image[py:py+ph, px:px+pw] = blended
    return image


def main():
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    t_last = time.time()
    fps_avg = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # -------------------------------
        # STEP 1: Detect person normally
        # -------------------------------
        results = model.predict(frame, conf=0.7, iou=0.7, verbose=False)

        patched_frame = frame.copy()

        for r in results:
            for b in r.boxes:
                cls_id = int(b.cls[0])
                if model.names[cls_id] == "person":
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    patched_frame = overlay_patch(
                        patched_frame, patch_img, (x1, y1, x2, y2)
                    )

        # -------------------------------
        # STEP 2: Re-run YOLO on patched image
        # -------------------------------
        adv_results = model.predict(patched_frame, conf=0.7, iou=0.7, verbose=False)

        annotated = patched_frame.copy()

        for r in adv_results:
            for b in r.boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                name = model.names[cls_id]

                color = (0, 0, 255) if name == "person" else (255, 255, 0)
                label = f"{name} {conf:.2f}"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )

        # FPS calc
        t_now = time.time()
        fps = 1 / max(1e-6, t_now - t_last)
        t_last = t_now
        fps_avg = fps if fps_avg == 0 else (0.9 * fps_avg + 0.1 * fps)

        cv2.putText(
            annotated, f"FPS: {fps_avg:.1f}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0, 255, 255), 2
        )

        cv2.imshow("YOLOv8 – Adversarial Patch Demo (q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()