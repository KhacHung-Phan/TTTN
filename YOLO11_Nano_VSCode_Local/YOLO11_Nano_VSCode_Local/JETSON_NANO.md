# Triển khai trên Jetson Nano

Phần này dành cho Jetson Nano GPU Maxwell, không áp dụng nguyên xi cho Orin Nano.
Train trên Colab hoặc máy có GPU. Nano chỉ nhận ONNX để dựng engine và suy luận.

## 1 Xuất trên máy train

Từ thư mục bộ kit, sau khi train xong:

```bash
python export_onnx.py --weights runs/train/nano_s42/weights/best.pt --imgsz 640 --out export_nano
```

Mô hình ONNX là FP32, batch 1, input vuông cố định, opset 12, không nhúng NMS.
Đây là cấu hình xuất thận trọng để thử với TensorRT 8.2, không phải bảo đảm mọi
bản JetPack đều parse thành công. Lưu build.log nếu parser báo lỗi.

## 2 Chuyển sang Nano

Chuyển thư mục export_nano và file jetson/benchmark_trt.py sang Nano. Dùng TensorRT
đi cùng JetPack đang cài; không pip install requirements_train.txt trên Nano.
Không chuyển engine dựng từ RTX/Colab sang Nano; dựng engine trên thiết bị đích.

Kiểm tra phiên bản và phần cứng bằng các lệnh đọc sau:

```bash
cat /etc/nv_tegra_release
python3 -c "import tensorrt as trt; print(trt.__version__)"
```

## 3 Dựng và đo engine FP16

Chạy từ thư mục chứa export_nano:

```bash
python3 benchmark_trt.py --onnx export_nano/model.onnx --out nano_benchmark --precision fp16 --workspace 512 --power-note "Ghi che do nguon va tan nhiet dang dung"
```

Nếu thiếu bộ nhớ, thử workspace 256, đóng ứng dụng thừa và giữ nguyên thiết lập
khi so sánh các mô hình. Script dùng trtexec sẵn trong JetPack, không cần torch.
Nano Maxwell dùng FP32/FP16, không chọn TensorRT INT8. FP16 là quyền lựa chọn
precision của builder; một số lớp vẫn có thể chạy FP32.

Nên chạy thêm bản FP32 để so sánh, đổi --precision fp32 và thư mục --out.
Mỗi lần chạy, giữ cùng chế độ nguồn, tản nhiệt, input và batch; chờ thiết bị ổn
định rồi đo. Đo nhiều lượt, lưu tất cả kết quả thay vì chỉ chọn lượt nhanh nhất.

## 4 Kết quả cần gửi

- build.log, benchmark.log, summary.json, times.json, device.json.
- metrics_val.json từ tập validation; metrics_test.json nếu có test độc lập.
- Kết quả baseline đo trên cùng Nano với cùng precision và input.

GPU Compute Time chỉ là thời gian chạy engine. 1000 / thời gian này không phải
FPS camera hoàn chỉnh: còn đọc/giải mã ảnh, letterbox, sao chép dữ liệu, NMS và
hiển thị. Cần kiểm tra độ chính xác sau xuất ONNX và sau dựng engine; kit đã có
kiểm tra ONNX trên CPU, nhưng chưa có thiết bị Nano để xác thực TensorRT FP16.

Nguồn phần cứng: https://developer.nvidia.com/embedded/jetson-nano
Nguồn precision Nano: https://forums.developer.nvidia.com/t/quantization-in-tensorrt/201227
Nguồn JetPack: https://forums.developer.nvidia.com/t/announcing-end-of-life-for-nvidia-jetpack-4-with-the-release-of-jetpack-4-6-6/314300
