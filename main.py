from ultralytics import YOLO
import cv2

# 1. Tải mô hình (sẽ tải file .pt nếu chưa có)
model = YOLO('yolov8m.pt') 

# 2. Chạy dự đoán
# QUAN TRỌNG: device='mps' sẽ kích hoạt GPU của chip M3
results = model.predict(
    source='test_image.jpg', 
    conf=0.10,      # GIẢM: Để giữ lại nhiều đối tượng yếu hơn (như xe máy nhỏ)
    iou=0.6,        # ĐIỀU CHỈNH: Giữ nguyên hoặc giảm nhẹ để tránh loại bỏ quá nhiều hộp
    imgsz=960,      # TĂNG: Cung cấp độ phân giải cao hơn (tăng độ chính xác, giảm tốc độ)
    device='mps'    
) 

# 3. Lấy, Hiển thị và LƯU KẾT QUẢ
for r in results:
    # Lấy ảnh có hộp giới hạn đã vẽ
    im_bgr = r.plot()  
    
    # --- PHẦN LƯU VÀ HIỂN THỊ KẾT QUẢ ---
    
    OUTPUT_FILE_NAME = "yolov8_result.jpg"
    
    # 3.1. Lưu ảnh vào thư mục hiện tại
    cv2.imwrite(OUTPUT_FILE_NAME, im_bgr)
    print(f"Đã lưu kết quả vào file: {OUTPUT_FILE_NAME} (trong thư mục hiện tại)")
    
    # 3.2. Hiển thị ảnh
    cv2.imshow("YOLOv8 Detection Result", im_bgr)

# Đóng cửa sổ sau khi nhấn phím
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Phát hiện hoàn tất. Ảnh kết quả đã được lưu trong thư mục: runs/detect/predict")