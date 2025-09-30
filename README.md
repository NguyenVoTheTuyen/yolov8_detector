## YOLOv8 Detector (macOS, Apple Silicon) — Hướng dẫn bằng conda

### Môi trường và yêu cầu

- **Hệ điều hành**: macOS (Apple Silicon M1/M2/M3)
- **Quản lý môi trường**: conda hoặc mamba
- **Python**: 3.10 hoặc 3.11
- **Công cụ**: Xcode Command Line Tools (nên có)

### 1) Tạo và kích hoạt môi trường conda

```bash
conda create -n yolov8 python=3.10 -y
conda activate yolov8
```

### 2) Cài PyTorch hỗ trợ Metal (MPS)

```bash
conda install pytorch torchvision torchaudio -c pytorch -c conda-forge -y
# Kiểm tra MPS khả dụng
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

### 3) Cài các thư viện cần thiết

```bash
pip install -r requirements.txt
```

Nếu môi trường không có GUI (khó mở cửa sổ hiển thị), cân nhắc:

```bash
pip install opencv-python-headless
```

Cài đặt model yolov8m.pt

```bash
wget https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8m.pt
```

### 4) Chuẩn bị tệp dữ liệu/mô hình

- Đặt các tệp sau trong cùng thư mục với `main.py`:
  - `test_image.jpg`: ảnh thử nghiệm
  - `yolov8m.pt`: trọng số YOLOv8 (có thể đổi sang bản khác nếu muốn)

### 5) Chạy

```bash
python main.py
```

Kết quả:

- Ảnh đầu ra có bbox: `yolov8_result.jpg` trong thư mục dự án.
- Một cửa sổ hiển thị ảnh sẽ bật lên; nhấn phím bất kỳ để đóng.

### Tùy chỉnh nhanh trong `main.py`

- Thay đổi ngưỡng và kích thước ảnh:
  - `conf=0.10`, `iou=0.6`, `imgsz=960`
- Chọn thiết bị:
  - macOS Apple Silicon: `device='mps'`
  - CPU: `device='cpu'`
  - NVIDIA CUDA (Linux/Windows): `device='0'` (nếu có CUDA)

### Khắc phục sự cố

- `torch.backends.mps.is_available() == False`:
  - Đổi `device='cpu'` để chạy trên CPU.
  - Cập nhật macOS/Xcode CLT; đảm bảo cài bản PyTorch từ kênh ở trên.
- `cv2.imshow` không mở cửa sổ:
  - Dùng `opencv-python-headless` và bỏ phần `imshow`; vẫn lưu `yolov8_result.jpg`.
- Thiếu trọng số/ảnh:
  - Kiểm tra đường dẫn `yolov8m.pt`, `test_image.jpg` đúng vị trí.
- Tải trọng số lần đầu lâu:
  - Cần Internet; các lần sau sẽ nhanh hơn.

### Cấu trúc dự án

```
yolov8_detector/
├─ main.py
├─ yolov8m.pt
├─ test_image.jpg
├─ yolov8_result.jpg  # được tạo sau khi chạy
└─ README.md
```

### Gợi ý nâng cấp

- Tách cấu hình tham số (conf, iou, imgsz, device) sang biến môi trường hoặc file `config`.
- Thêm CLI với `argparse` để chọn ảnh vào/ra, trọng số, kích thước.
- Tích hợp xuất JSON kết quả (bbox, lớp, độ tin cậy) cho hậu xử lý.
