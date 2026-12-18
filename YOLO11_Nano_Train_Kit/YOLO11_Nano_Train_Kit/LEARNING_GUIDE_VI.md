# Nội dung học gắn với thí nghiệm YOLO11 Nano

Chưa có kết quả thật nên chưa thể kết luận UIBLite hay SCDown tốt hơn cho bài
toán của bạn. Các kiến thức dưới đây giúp đọc kết quả và giải thích được thay đổi.

| Thứ tự | Nội dung | Cần giải thích được |
|---|---|---|
| 1 | Tensor, feature map, kênh, kernel, stride | Vì sao 640 trở thành 80, 40, 20 ở P3/P4/P5; kích thước nhánh phải khớp |
| 2 | Conv, BatchNorm, SiLU, residual, Concat | Mỗi khối làm gì, Conv-BN fusion khác với bỏ activation như thế nào |
| 3 | Depthwise và Pointwise | Depthwise xử lý không gian, 1x1 trộn kênh; ít phép tính chưa chắc ít độ trễ |
| 4 | C3k2 và UIBLite | Phân biệt shell e=0.5 với expansion=1.0 của UIB; tại sao project không activation |
| 5 | SCDown | Pointwise trước rồi depthwise stride 2; tại sao 1x1 vẫn làm việc ở độ phân giải đầu vào |
| 6 | Transfer learning và huấn luyện | Phần nào tải trọng số cũ, phần nào ngẫu nhiên; loss box/cls/DFL, learning rate, epochs |
| 7 | Đánh giá phát hiện | Precision, Recall, PR curve, mAP50, mAP50-95; phân tích từng lớp và vật thể nhỏ |
| 8 | Thí nghiệm đối chứng | Baseline, ablation, cùng split/seed/epochs/input; seed lặp lại và biến thiên kết quả |
| 9 | ONNX, TensorRT, FP32/FP16 | Dựng engine theo thiết bị, đối chiếu đầu ra; GPU latency khác FPS toàn pipeline |
| 10 | Low-Rank, PConv, tái tham số hóa | Học sau khi vòng đầu xác định được điểm nghẽn; chưa tích hợp vào bản nano này |

Khi gửi lại kết quả, có thể chốt:

1. Mô hình kết hợp có tốt hơn baseline với cùng điều kiện không.
2. UIBLite hay SCDown đóng góp vào độ chính xác, bộ nhớ và độ trễ.
3. Lớp người/lửa/khói nào bị giảm Recall; thay đổi có đáng giữ không.
4. Nên học sâu tiếp kiến trúc mạng, huấn luyện hay tối ưu pipeline triển khai.

Chỉ train bản kết hợp chưa phân biệt được tác dụng từng kỹ thuật. Nếu đủ tài
nguyên, chạy cả baseline, uib, scdown, nano; lặp seed 42, 43, 44 cho các ứng viên
cuối. Dùng val để chọn phương án và chỉ dùng test độc lập cho đánh giá cuối.
