# baseline_webcam_yolov8.py
import cv2
from ultralytics import YOLO
import time
import art

def main():
    # Choose a small model to start; switch to 'yolov8s.pt' if needed
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(0)  # 0 = default webcam
    # Optional: set resolution and FPS if your camera supports it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    fps_avg = 0.0
    t_last = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Inference
        results = model.predict(
            frame,
            conf=0.75,      # confidence threshold
            iou=0.75,       # NMS IoU threshold
            verbose=False
        )

        annotated = frame.copy()

        # Draw results
        for r in results:
            boxes = r.boxes
            names = model.names
            for b in boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                cls_id = int(b.cls[0].item())
                conf   = float(b.conf[0].item())
                label  = f"{names.get(cls_id, cls_id)} {conf:.2f}"
                color  = (0, 255, 0) if names.get(cls_id, "") == "person" else (255, 200, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, label, (x1, max(10, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # FPS
        t_now = time.time()
        fps = 1.0 / max(1e-6, (t_now - t_last))
        t_last = t_now
        fps_avg = 0.9 * fps_avg + 0.1 * fps if fps_avg > 0 else fps
        cv2.putText(annotated, f"FPS: {fps_avg:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        cv2.imshow("YOLOv8 Webcam (q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
