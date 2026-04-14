# Face Mask Monitor

Real-time Face Mask Classification using EfficientNetB0 + MediaPipe.

## Cấu trúc project

```
mask_monitor/
├── dataset/
│   ├── with_mask/        ← đeo đúng, che kín mũi và miệng
│   ├── without_mask/     ← không đeo khẩu trang
│   └── mask_incorrect/   ← đeo sai: lộ mũi, lộ miệng, đeo dưới cằm, đeo một nửa mặt
├── models/
│   └── mask_classifier.keras   (tạo sau khi train)
├── train.py
├── app.py
└── requirements.txt
```

## Cài đặt môi trường

```bash
pip install -r requirements.txt
```

> **Khuyến nghị**: Tạo virtual environment trước khi cài.
> ```bash
> python -m venv venv
> venv\Scripts\activate   # Windows
> pip install -r requirements.txt
> ```

---

## BƯỚC 1 — Chuẩn bị Dataset

Tự tải và sắp xếp ảnh vào **3 thư mục** trong `dataset/`:

| Thư mục | Nội dung |
|---|---|
| `dataset/with_mask/` | Ảnh đeo đúng khẩu trang — che kín cả mũi và miệng |
| `dataset/without_mask/` | Ảnh không đeo khẩu trang |
| `dataset/mask_incorrect/` | Ảnh đeo sai: lộ mũi, lộ miệng, đeo dưới cằm, đeo một nửa mặt |

### Nguồn dataset gợi ý

1. [Face Mask Detection — Kaggle](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
2. [Face Mask 12K Images Dataset — Kaggle](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset)
3. [Face Mask Wearer / Not Wearer / Incorrect Mask — Kaggle](https://www.kaggle.com/datasets/spandanpatnaik09/face-mask-wearer-not-wearer-incorrect-mask)

**Cách gộp**: Tải về, giải nén, copy ảnh từ các nguồn vào đúng thư mục tương ứng.  
Định dạng ảnh được hỗ trợ: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

---

## BƯỚC 2 — Training

```bash
python train.py
```

Script sẽ:
- In số ảnh từng class trước và sau oversampling
- Train EfficientNetB0 với 3 kỹ thuật xử lý class imbalance
- Lưu model tốt nhất vào `models/mask_classifier.keras`
- In `classification_report` với đủ 3 class names
- Lưu biểu đồ loss + accuracy vào `models/training_plot.png`

---

## BƯỚC 3 — Chạy ứng dụng

```bash
python app.py
```

Menu khởi động:
```
╔══════════════════════════════════════╗
║      FACE MASK MONITOR v1.0          ║
╠══════════════════════════════════════╣
║  [1]  Camera máy tính (Webcam)       ║
║  [2]  Video có sẵn                   ║
╚══════════════════════════════════════╝
```

- **[1]**: Dùng webcam mặc định (index 0)
- **[2]**: Nhập đường dẫn file video (`.mp4`, `.avi`, v.v.)
- **[Q]**: Nhấn Q trong cửa sổ video để thoát

### Màu bounding box

| Màu | Class |
|---|---|
| 🟢 Xanh lá | Đeo đúng (`with_mask`) |
| 🔴 Đỏ | Không đeo (`without_mask`) |
| 🟠 Cam | Đeo sai (`mask_incorrect`) |

---

## Kiến trúc Model

| Layer | Thông số |
|---|---|
| Base | EfficientNetB0 (ImageNet weights, frozen) |
| Pooling | GlobalAveragePooling2D |
| Dense-1 | 256 units, ReLU, Dropout 0.5 |
| Dense-2 | 128 units, ReLU, Dropout 0.3 |
| Output | 3 units, Softmax |
| Optimizer | Adam (lr=1e-4) |
| Loss | Categorical Crossentropy |

### Xử lý Class Imbalance (3 kỹ thuật đồng thời)
1. **Class Weighting** — `compute_class_weight('balanced')` tự động cân chỉnh trọng số từng class
2. **Dual Augmentation** — `normal_aug` cho ảnh thường, `minority_aug` (mạnh hơn) cho class thiểu số
3. **Manual Oversampling** — Sinh thêm ảnh cho `mask_incorrect` đến 75% class lớn nhất

---

## Yêu cầu hệ thống

- Python 3.9 – 3.11
- RAM ≥ 8 GB (khuyến nghị 16 GB)
- GPU CUDA (tùy chọn, tăng tốc độ training đáng kể)
