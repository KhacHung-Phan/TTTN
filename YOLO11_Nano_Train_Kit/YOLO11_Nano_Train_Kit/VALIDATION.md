# Phạm vi kiểm tra thực tế

Bộ kit được kiểm tra trên Linux, Python 3.12.14, PyTorch 2.5.1 CPU,
torchvision 0.20.1, Ultralytics 8.3.221, ONNX 1.17.0 và ONNX Runtime 1.20.1.
Không có CUDA hoặc Jetson Nano trong môi trường kiểm tra này.

| Kiểm tra | Kết quả |
|---|---|
| Khởi tạo đủ bốn biến thể | Đạt |
| Vị trí khối và stride 8/16/32 | Đạt |
| Forward và backward hữu hạn trên cả bốn model | Đạt |
| Chuyển trọng số chung từ donor 80 lớp sang model 3 lớp | Đạt với donor ngẫu nhiên; không kiểm chứng chất lượng pretrained |
| Train một epoch với loss phát hiện trên dữ liệu giả lập | Đạt, bản kết hợp |
| Nạp lại best.pt trong tiến trình khác và chạy validation | Đạt |
| Dựng lại model từ YAML lưu trong checkpoint | Đạt, vẫn giữ UIBLite và SCDown |
| Xuất ONNX opset 12 và onnx.checker | Đạt với input 64 và 640 |
| Đối chiếu PyTorch và ONNX Runtime ở 640 | Đạt, sai lệch tuyệt đối lớn nhất 0.0001221 trên tensor đầu ra thử nghiệm |
| Đóng ZIP kết quả | Đạt |
| Train trên GPU/Colab | Chưa chạy trong môi trường tạo kit |
| Dataset thật của người dùng | Chưa có để train và đánh giá |
| Dựng TensorRT FP16 và đo trên Nano | Chưa kiểm tra do chưa có phần cứng |

Các kiểm tra này xác nhận đường đi kỹ thuật, không chứng minh mAP, Recall hay
FPS tốt hơn. Chưa có bộ trọng số đã train trên dữ liệu thật trong ZIP.
Các số mAP bằng 0 ở lượt giả lập không phải kết quả của bài toán drone.

## Độ phức tạp trước fusion với 3 lớp và input 640

| Biến thể | Tham số | GFLOPs ước tính |
|---|---:|---:|
| baseline | 2,590,425 | 6.440448 |
| uib | 2,534,617 | 6.263091 |
| scdown | 2,201,433 | 6.062592 |
| nano | 2,145,625 | 5.885235 |

Bản nano giảm khoảng 17.2% tham số và 8.6% GFLOPs ước tính. Thay số lớp hoặc
kích thước ảnh sẽ làm các số này thay đổi. GFLOPs thấp hơn không bảo đảm FPS cao
hơn. Xem model_inspection/ và verification/ để đối chiếu dữ liệu kiểm tra.

## Chạy lại kiểm tra chức năng

Từ thư mục bộ kit với requirements đã cài:

```bash
python tests/smoke_pipeline.py --out /tmp/nano_test_new
```

Dùng một thư mục out mới mỗi lần chạy để tránh cộng dồn tên run cũ. Kiểm tra này
tự tạo hình màu và nhãn giả lập; không tải hoặc sử dụng dataset thật của bạn.
