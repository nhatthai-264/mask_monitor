import os
import sys
import time
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# ====================== CONSTANTS ======================
CLASS_NAMES = ["with_mask", "without_mask", "mask_incorrect"]
COLORS = {
    "with_mask":      (0, 200, 0),      # xanh lá
    "without_mask":   (0, 0, 220),      # đỏ
    "mask_incorrect": (0, 140, 255),    # cam
}

FACE_CONF = 0.65          # Giảm nhẹ để bù cho việc khẩu trang che khuất mặt
INCORRECT_THRESH = 0.35
IMG_SIZE = 224
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "mask_classifier.keras")

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.65
THICKNESS = 2

mp_face_detection = mp.solutions.face_detection

# ====================== UI HELPERS ======================
def draw_stats_panel(frame, n_correct: int, n_no_mask: int, n_incorrect: int):
    panel_x, panel_y = 10, 10
    panel_w, panel_h = 240, 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Dùng text không dấu để tránh lỗi hiển thị ?? trên OpenCV
    lines = [
       (f"  Deo dung:      {n_correct}",   (0, 200,   0)),
       (f"  Khong deo:     {n_no_mask}",   (60,  60, 220)),
       (f"  Deo sai cach:  {n_incorrect}", (0, 140, 255)),
    ]
    icons = ["OK ", "X  ", "!  "]
    y0 = panel_y + 35
    for i, ((text, color), icon) in enumerate(zip(lines, icons)):
        y = y0 + i * 28
        cv2.putText(frame, icon + text, (panel_x + 8, y), FONT, 0.55, color, 1, cv2.LINE_AA)

def draw_fps(frame, fps: float):
    label = f"FPS: {fps:.1f}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    x, y = frame.shape[1] - tw - 15, 30
    cv2.rectangle(frame, (x - 5, y - th - 5), (x + tw + 5, y + 5), (0, 0, 0), -1)
    cv2.putText(frame, label, (x, y), FONT, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

def draw_face_result(frame, x1, y1, x2, y2, label: str, conf: float):
    color = COLORS[label]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    disp = label.replace("_", " ").title()
    text = f"{disp}: {conf*100:.1f}%"
    cv2.putText(frame, text, (x1, y1 - 10), FONT, 0.5, color, 2, cv2.LINE_AA)

def classify_mask(pred: np.ndarray) -> tuple[int, float]:
    if pred[2] > INCORRECT_THRESH:
        return 2, float(pred[2])
    idx = np.argmax(pred[:2])
    return idx, float(pred[idx])

# ====================== MAIN ======================
def main():
    source = get_source()

    if not os.path.exists(MODEL_PATH):
        print(f"\n[LỖI] Không tìm thấy model tại: {MODEL_PATH}")
        sys.exit(1)

    print(f"\n[INFO] Đang tải model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Mở Camera với CAP_DSHOW cho Windows
    if isinstance(source, int):
       cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[LỖI] Không thể mở nguồn: {source}. Kiem tra lai Device Manager hoac Fn+F6.")
        sys.exit(1)

    detector = mp_face_detection.FaceDetection(
        model_selection=1, # 1 hỗ trợ khoảng cách xa hơn 0
        min_detection_confidence=FACE_CONF
    )

    print("\n[INFO] Dang chay... Nhan Q de thoat.\n")

    TARGET_FPS = 5
    prev_time = time.time()

    with detector:
        while True:
            start_loop = time.time()
            ret, frame = cap.read()
            if not ret: break

            h, w = frame.shape[:2]
            display_frame = frame.copy()

            # AI Processing
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb)

            n_correct = n_no_mask = n_incorrect = 0

            if results.detections:
                face_crops, face_coords = [], []
                for det in results.detections:
                    bb = det.location_data.relative_bounding_box
                    x1, y1 = max(0, int(bb.xmin * w)), max(0, int(bb.ymin * h))
                    x2, y2 = min(w - 1, int((bb.xmin + bb.width) * w)), min(h - 1, int((bb.ymin + bb.height) * h))

                    if x2 - x1 < 40: continue
                    
                    crop = frame[y1:y2, x1:x2]
                    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
                    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    face_crops.append(preprocess_input(crop.astype(np.float32)))
                    face_coords.append((x1, y1, x2, y2))

                if face_crops:
                    preds = model.predict(np.array(face_crops), verbose=0)
                    for pred, (x1, y1, x2, y2) in zip(preds, face_coords):
                        idx, conf = classify_mask(pred)
                        label = CLASS_NAMES[idx]
                        if idx == 0: n_correct += 1
                        elif idx == 1: n_no_mask += 1
                        else: n_incorrect += 1
                        draw_face_result(display_frame, x1, y1, x2, y2, label, conf)

            # FPS Control
            draw_stats_panel(display_frame, n_correct, n_no_mask, n_incorrect)
            
            # Tính toán sleep để ép về 5 FPS
            loop_time = time.time() - start_loop
            sleep_time = (1.0 / TARGET_FPS) - loop_time
            if sleep_time > 0:
                time.sleep(sleep_time)
            
            actual_fps = 1.0 / (time.time() - start_loop)
            draw_fps(display_frame, actual_fps)

            cv2.imshow("Face Mask Monitor v1.0", display_frame)
            if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')): break

    cap.release()
    cv2.destroyAllWindows()

def print_menu():
    print("\n" + "="*40)
    print("      FACE MASK MONITOR v1.0")
    print("="*40)
    print(" [1] Webcam")
    print(" [2] Video file")
    print("="*40)

def get_source():
    print_menu()
    c = input("Chon (1/2): ").strip()
    if c == "1": return 0
    path = input("Path video: ").strip().replace('"', '')
    return path if os.path.exists(path) else 0

if __name__ == "__main__":
    main()