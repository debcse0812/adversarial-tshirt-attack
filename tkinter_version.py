# tk_yolov8_viewer.py
# Tkinter app: Start/Stop webcam, show YOLOv8 detections on a Canvas with controls and status.

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import platform
import cv2
from PIL import Image, ImageTk

# Ultralytics YOLO (PyTorch-backed)
from ultralytics import YOLO

# Try torch to choose device nicely (YOLO itself depends on torch)
try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


class YoloTkApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("YOLOv8 Webcam (Tkinter)")
        self.geometry("1150x800")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # ---------------- State ----------------
        self.cap = None
        self.running = False
        self.reader_thread = None
        self.frame_lock = threading.Lock()
        self.current_frame = None       # latest annotated BGR frame to display
        self.photo = None               # Tkinter image reference

        self.cam_indices = list(range(0, 6))  # probe camera indices 0..5
        self.selected_cam = tk.IntVar(value=0)

        self.selected_res = tk.StringVar(value="1280x720")
        self.conf_thresh = tk.DoubleVar(value=0.35)  # moderate default
        self.iou_thresh = tk.DoubleVar(value=0.45)   # standard NMS IoU
        self.fps_target = tk.IntVar(value=30)

        # ---------------- Model ----------------
        try:
            # Choose a small, fast model by default
            self.model = YOLO("yolov8n.pt")
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Failed to load YOLO model: {e}")
            raise

        self.device = "cpu"
        if TORCH_AVAILABLE and torch.cuda.is_available():
            self.device = "cuda"
            try:
                self.model.to(self.device)
            except Exception:
                # Fallback to CPU if moving to CUDA fails
                self.device = "cpu"

        # ---------------- UI ----------------
        self._build_ui()
        self.after(200, self._probe_cameras)  # populate camera list after UI shows

    # ============== UI Construction ==============
    def _build_ui(self):
        # Top control bar
        ctrl = ttk.Frame(self, padding=10)
        ctrl.pack(side=tk.TOP, fill=tk.X)

        # Camera selector
        ttk.Label(ctrl, text="Camera:").pack(side=tk.LEFT, padx=(0, 6))
        self.cam_combo = ttk.Combobox(ctrl, width=20, state="readonly")
        self.cam_combo.pack(side=tk.LEFT, padx=(0, 12))
        self.cam_combo.bind("<<ComboboxSelected>>", self._on_cam_change)

        # Refresh cameras
        self.refresh_btn = ttk.Button(ctrl, text="Refresh", command=self._probe_cameras, width=8)
        self.refresh_btn.pack(side=tk.LEFT, padx=(0, 12))

        # Resolution selector
        ttk.Label(ctrl, text="Resolution:").pack(side=tk.LEFT, padx=(0, 6))
        self.res_combo = ttk.Combobox(
            ctrl,
            values=["640x480", "1280x720", "1920x1080"],
            state="readonly",
            width=12,
            textvariable=self.selected_res
        )
        self.res_combo.pack(side=tk.LEFT, padx=(0, 12))
        self.res_combo.current(1)  # default 1280x720
        self.res_combo.bind("<<ComboboxSelected>>", self._on_res_change)

        # Conf/IoU/FPS controls
        ttk.Label(ctrl, text="Conf:").pack(side=tk.LEFT, padx=(0, 6))
        self.conf_spin = ttk.Spinbox(ctrl, from_=0.05, to=0.95, increment=0.05, width=6,
                                     textvariable=self.conf_thresh)
        self.conf_spin.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(ctrl, text="IoU:").pack(side=tk.LEFT, padx=(0, 6))
        self.iou_spin = ttk.Spinbox(ctrl, from_=0.1, to=0.9, increment=0.05, width=6,
                                    textvariable=self.iou_thresh)
        self.iou_spin.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(ctrl, text="FPS:").pack(side=tk.LEFT, padx=(0, 6))
        self.fps_spin = ttk.Spinbox(ctrl, from_=10, to=60, width=6, textvariable=self.fps_target)
        self.fps_spin.pack(side=tk.LEFT, padx=(0, 12))

        # Start/Stop buttons
        self.start_btn = ttk.Button(ctrl, text="Start Camera", command=self.start_camera)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_btn = ttk.Button(ctrl, text="Stop", command=self.stop_camera, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT)

        # Status bar (bottom)
        self.status_var = tk.StringVar(value=f"Model: yolov8n.pt | Device: {self.device} | Idle")
        status = ttk.Label(self, textvariable=self.status_var, anchor="w", relief=tk.SUNKEN)
        status.pack(side=tk.BOTTOM, fill=tk.X)

        # Display area (Canvas inside a frame)
        disp = ttk.Frame(self, padding=(10, 0, 10, 10))
        disp.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(disp, bg="#000000", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Repaint on resize to keep aspect fit
        self.bind("<Configure>", self._on_resize)

    # ============== Camera Probing & Selection ==============
    def _probe_cameras(self):
        """Probe camera indices, populate combobox."""
        items = []
        for idx in self.cam_indices:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if platform.system() == "Windows" else cv2.VideoCapture(idx)
            if cap.isOpened():
                items.append((idx, f"Camera {idx}"))
            cap.release()

        if not items:
            items = [(0, "Camera 0 (unverified)")]

        self.cam_combo["values"] = [f"{name} ({idx})" for idx, name in items]
        self.cam_combo.current(0)
        self.selected_cam.set(items[0][0])

    def _on_cam_change(self, event=None):
        sel = self.cam_combo.get()
        try:
            idx = int(sel.rsplit("(", 1)[1].rstrip(")"))
            self.selected_cam.set(idx)
        except Exception:
            pass

    # ============== Start/Stop Camera ==============
    def _on_res_change(self, event=None):
        if self.cap and self.running:
            self._apply_resolution()

    def _apply_resolution(self):
        try:
            w, h = map(int, self.selected_res.get().split("x"))
        except Exception:
            w, h = 1280, 720
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, int(self.fps_target.get()))

    def start_camera(self):
        if self.running:
            return
        idx = int(self.selected_cam.get())

        # Open camera (use DirectShow on Windows for stability)
        if platform.system() == "Windows":
            self.cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(idx)

        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Camera Error", f"Could not open camera index {idx}.")
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
            return

        self._apply_resolution()

        # Read back actual capture size
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set(
            f"Camera {idx} running… {actual_w}x{actual_h} | Model: yolov8n.pt | Device: {self.device}"
        )

        # Start frame reader thread
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()

        # Start UI update loop
        self.after(10, self._update_canvas)

    def stop_camera(self):
        if not self.running:
            return
        self.running = False
        self.status_var.set("Stopping camera…")

    # ============== Frame Reader + Inference ==============
    def _reader_loop(self):
        last_time = 0.0

        # Optional small warmup
        for _ in range(2):
            if not self.running or not self.cap:
                break
            ok, _ = self.cap.read()
            if not ok:
                break

        while self.running and self.cap:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            # ---- YOLO Inference ----
            try:
                results = self.model.predict(
                    frame,
                    conf=float(self.conf_thresh.get()),
                    iou=float(self.iou_thresh.get()),
                    verbose=False,
                    device=self.device
                )
            except Exception as e:
                # If something goes wrong, stop gracefully and inform user
                self.status_var.set(f"Inference error: {e}")
                break

            annotated = frame.copy()

            # For a single image/frame, use results[0]
            r = results[0]
            names = getattr(r, "names", None) or getattr(self.model, "names", {})
            det_count = 0
            top_classes = []

            if r.boxes is not None and len(r.boxes) > 0:
                det_count = len(r.boxes)
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    cls_id = int(b.cls[0].item())
                    conf   = float(b.conf[0].item())
                    cls_name = names.get(cls_id, str(cls_id))
                    top_classes.append(cls_name)

                    # Green for person, amber for other classes
                    color = (0, 255, 0) if cls_name == "person" else (255, 200, 0)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated, f"{cls_name} {conf:.2f}", (x1, max(16, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:
                # Optional: faint border to confirm drawing even with zero detections
                h, w = annotated.shape[:2]
                cv2.rectangle(annotated, (5, 5), (w - 5, h - 5), (64, 64, 64), 1)

            # FPS (based on reader loop)
            now = time.time()
            fps = 1.0 / max(1e-6, (now - last_time)) if last_time else 0.0
            last_time = now
            cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

            # Publish frame thread-safely
            with self.frame_lock:
                self.current_frame = annotated

            # Update status (top 3 classes preview)
            cls_preview = ", ".join(top_classes[:3]) if top_classes else "—"
            self.status_var.set(f"Detections: {det_count} | Classes: {cls_preview} | FPS: {fps:.1f}")

            # Throttle to target FPS
            target_dt = 1.0 / max(1, int(self.fps_target.get()))
            elapsed = time.time() - now
            time.sleep(max(0.0, target_dt - elapsed))

        # Cleanup after loop exits
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        self.status_var.set("Camera stopped.")
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)

    # ============== Canvas Update ==============
    def _update_canvas(self):
        if not self.running:
            return

        frame_bgr = None
        with self.frame_lock:
            if self.current_frame is not None:
                frame_bgr = self.current_frame.copy()

        if frame_bgr is not None:
            # BGR -> RGB for Tk
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Fit to canvas while preserving aspect
            c_w = max(1, self.canvas.winfo_width())
            c_h = max(1, self.canvas.winfo_height())
            img = Image.fromarray(frame_rgb)

            img_aspect = img.width / img.height
            canvas_aspect = c_w / c_h

            if img_aspect > canvas_aspect:
                new_w = c_w
                new_h = int(c_w / img_aspect)
            else:
                new_h = c_h
                new_w = int(c_h * img_aspect)

            img_resized = img.resize((max(1, new_w), max(1, new_h)), Image.BILINEAR)
            self.photo = ImageTk.PhotoImage(image=img_resized)  # keep ref on self

            self.canvas.delete("all")
            x0 = (c_w - new_w) // 2
            y0 = (c_h - new_h) // 2
            self.canvas.create_image(x0, y0, anchor=tk.NW, image=self.photo)

        # Schedule next repaint
        self.after(10, self._update_canvas)

    def _on_resize(self, event):
        # Trigger a quick repaint on resize
        if self.running:
            self.after(50, self._update_canvas)

    # ============== Shutdown ==============
    def on_close(self):
        # Graceful shutdown
        self.stop_camera()
        self.after(150, self.destroy)


if __name__ == "__main__":
    app = YoloTkApp()
    app.mainloop()