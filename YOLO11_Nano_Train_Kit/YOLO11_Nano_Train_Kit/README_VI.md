# YOLO11n tùy biến để train thử và triển khai Jetson Nano

Bộ kit cung cấp một kiến trúc phát hiện đối tượng hoàn chỉnh dựa trên YOLO11n,
thay có chọn lọc các khối bằng UIBLite và SCDown. Train trên Colab hoặc PC có GPU;
sau đó xuất ONNX và dựng TensorRT FP16 trên Jetson Nano. Đây là mô hình thử nghiệm,
chưa có trọng số đã học trên dữ liệu của bạn và chưa có số đo FPS trên Nano.

## Bắt đầu nhanh

Giải nén ZIP, mở terminal trong thư mục YOLO11_Nano_Train_Kit. Dùng Python
3.10–3.12 trên máy train; nên dùng môi trường ảo riêng. Ví dụ Colab ở notebook
START_COLAB.ipynb. Colab cần bật GPU và có dataset của bạn.

```bash
python -m pip install -r requirements_train.txt
python train.py --variant nano --data /duong/dan/data.yaml --epochs 100 --imgsz 640 --batch 8 --device 0 --name nano_s42
```

`--data` phải là file data.yaml thật của bộ dữ liệu theo định dạng YOLO detection.
Không cần sửa nc trong model YAML: chương trình lấy số lớp từ data.yaml.
dataset_example.yaml chỉ minh họa ba lớp fire/human/smoke; thứ tự names phải đúng
với ID trong nhãn của bạn. Ảnh nhiệt một kênh được loader thông thường đọc thành
ba kênh để dùng nhánh pretrained; nếu có pipeline nhiệt hoặc fusion riêng, cần
điều chỉnh dữ liệu và loader trước khi train.

Mặc định tải yolo11n.pt để khởi tạo phần trọng số tương thích, cần Internet ở
lần tải đầu. Có thể dùng `--pretrained /duong/dan/yolo11n.pt`. Khối mới bắt đầu
ngẫu nhiên, không được xem là đã pretrained. `--pretrained none` train từ đầu;
khi so sánh phải dùng cùng chính sách khởi tạo cho mọi biến thể.

Nếu thiếu VRAM, giảm batch xuống 4 hoặc 2 cho mọi phiên bản so sánh. Có thể dùng
`--amp` trên GPU sau khi xác minh chạy ổn, và phải giữ thiết lập này nhất quán.
Không cần train trên Nano. Kit giới hạn một GPU hoặc CPU, chưa kiểm thử DDP.

## Kiến trúc thực sự đã thay

| Layer | YOLO11n gốc | Bản nano | Điều được giữ |
|---|---|---|---|
| 5 | Conv 3x3 stride 2 | SCDown | Độ phân giải P4 và số kênh đầu ra |
| 7 | Conv 3x3 stride 2 | SCDown | Độ phân giải P5 và số kênh đầu ra |
| 13 | C3k2 với Bottleneck thường | C3k2UIB với UIBLite | Shell chia nhánh/Concat và số kênh đầu ra |
| 19 | C3k2 với Bottleneck thường | C3k2UIB với UIBLite | Shell chia nhánh/Concat và số kênh đầu ra |

UIBLite: PW 1x1 + BN + SiLU -> DW 3x3 + BN + SiLU -> PW 1x1 + BN,
cộng identity khi cùng kích thước. Expansion bên trong UIBLite là 1.0. Đây là
biến thể dựa trên ý tưởng báo cáo, không tuyên bố sao chép đúng mã chưa được cung
cấp hoặc toàn bộ MobileNetV4. Giữ SiLU, SPPF, C2PSA và Detect ba mức P3/P4/P5.
Không thêm Low-Rank, PConv, Ghost, R-ELAN, bỏ P5 hoặc INT8 ở vòng đầu này.

Các YAML có đủ Backbone, Neck và Detect; custom token C3k2UIB được lớp
NanoDetectionModel xây dựng. **Luôn dùng train.py trong kit. Không chạy lệnh
stock `yolo train model=configs/yolo11n_nano.yaml`.** Trainer riêng bảo đảm các
khối tùy biến vẫn tồn tại khi thư viện dựng lại mô hình cho train hoặc resume.
Không chỉnh sửa file trong site-packages. Giữ thư mục nano_yolo khi nạp .pt.

Kiểm tra graph và độ phức tạp trước train:

```bash
python inspect_model.py --nc 3 --imgsz 640
```

Đổi nc theo dataset của bạn. model_inspection/comparison.json và các bảng CSV
trong gói là kết quả đo cấu trúc với nc=3, không phải kết quả độ chính xác.

## Đánh giá sau train

```bash
python evaluate.py --weights runs/train/nano_s42/weights/best.pt --data /duong/dan/data.yaml --split val --imgsz 640 --device 0
python pack_results.py --run runs/train/nano_s42 --include-weights
```

Gửi lại nano_s42_send_back.zip được tạo trong runs/train. ZIP chứa kết quả,
đồ thị, thông tin môi trường và best.pt nếu bật include-weights; không sao chép
dataset. Nếu tên run đã tồn tại, Ultralytics tạo tên mới; dùng đường dẫn chính
xác được in sau train, không mặc định luôn là nano_s42.

evaluate.py lưu metrics_val.json gồm mAP50, mAP50-95, Precision/Recall từng lớp.
AP được đo với conf=0.001 để tạo đường PR, không ép conf=0.45 như một số phép
đếm dự đoán. P/R do Ultralytics chọn theo điểm F1; không phải P/R tại mọi ngưỡng.
Thời gian đo trên Colab/PC không được báo cáo như FPS Nano.

Nếu có test độc lập, dùng `--split test` sau khi chọn cấu hình bằng validation.
Chia train/val/test theo video hoặc phiên quay để tránh các khung hình gần giống
nhau xuất hiện ở nhiều split. Không tự ý đổi thứ tự names so với nhãn.

## Đối chứng để kết luận được từng phương pháp

Bốn YAML dùng cùng khung YOLO11n và cùng ba đầu ra:

| --variant | UIBLite layer 13/19 | SCDown layer 5/7 |
|---|---|---|
| baseline | Không | Không |
| uib | Có | Không |
| scdown | Không | Có |
| nano | Có | Có |

Ví dụ chạy baseline với cùng thiết lập:

```bash
python train.py --variant baseline --data /duong/dan/data.yaml --epochs 100 --imgsz 640 --batch 8 --device 0 --name baseline_s42
```

Chạy tương tự cho uib và scdown nếu đủ tài nguyên. Mặc định AdamW, lr0=0.001,
seed=42, deterministic=True, train đủ ngân sách epochs, AMP tắt. Không thay đổi
đồng thời input/epochs/batch giữa các phương án rồi quy kết chênh lệch cho khối.
Đây là recipe khởi đầu, chưa khẳng định siêu tham số tối ưu cho dữ liệu của bạn.
Với các ứng viên cuối, lặp thêm seed và báo cáo trung bình/độ biến thiên.

## Xuất cho Nano

```bash
python export_onnx.py --weights runs/train/nano_s42/weights/best.pt --imgsz 640 --out export_nano
```

Đọc JETSON_NANO.md để dựng engine FP16 và lưu số đo. Không cài requirements train
lên Nano. Trước kết luận cần đối chiếu độ chính xác sau chuyển đổi và đo Nano.

## Tiếp tục lượt train bị gián đoạn

```bash
python train.py --data /duong/dan/data.yaml --resume runs/train/nano_s42/weights/last.pt --device 0
```

Đây là resume checkpoint chưa hoàn tất, không phải yêu cầu train thêm sau một
lượt đã kết thúc. Giữ checkpoint, dữ liệu và thư mục nano_yolo tương ứng.

## File cần đọc

- configs/yolo11n_nano.yaml: cấu trúc model kết hợp.
- nano_yolo/blocks.py: mã UIBLite và C3k2UIB.
- nano_yolo/model.py và trainer.py: dựng và giữ graph tùy biến.
- LEARNING_GUIDE_VI.md: nội dung học và cách kết luận sau khi có kết quả.
- VALIDATION.md và verification/: phạm vi đã kiểm tra thực tế trong môi trường tạo kit.

## Nguồn kỹ thuật

- Ultralytics v8.3.221: https://github.com/ultralytics/ultralytics/tree/v8.3.221
- Model YAML: https://docs.ultralytics.com/guides/model-yaml-config/
- MobileNetV4 UIB: https://arxiv.org/abs/2404.10518
- Báo cáo CK DA1 do bạn cung cấp: tham khảo DW/PW, UIBLite, SCDown và cách đối chứng.

Kit được xây trên Ultralytics AGPL-3.0; xem LICENSE_NOTICE.txt.
