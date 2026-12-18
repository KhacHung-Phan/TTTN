# Bản vá dùng Ultralytics 8.4.50 đã cài

Máy bạn đã xác nhận Python 3.12, torch 2.11.0+cu126, torchvision 0.26.0+cu126,
Ultralytics 8.4.50, CUDA=True và NVIDIA GeForce RTX 3050 Ti Laptop GPU.

## Cập nhật code

1. Giải nén bản vá này.
2. Chép thư mục nano_yolo trong bản vá vào thư mục code đang có run_local.py.
   Chấp nhận thay nano_yolo/__init__.py. Thư mục này chỉ bổ sung/thay file đó;
   giữ nguyên blocks.py, model.py, trainer.py, common.py đang có.
3. Có thể chép thêm tests/smoke_pipeline.py nếu muốn chạy lại phép thử chức năng.
4. Giữ nguyên local_config.yaml bạn đã điền đường dẫn thermal.yaml.

Bản vá mở hỗ trợ phiên bản 8.4.50 sau khi đã kiểm tra train/checkpoint/ONNX.
Model và các vị trí thay UIBLite/SCDown giữ nguyên. Test backward được cập nhật
để đọc output training dạng dictionary của Ultralytics mới.

## Dùng Python hiện có

Trong Terminal đang ở E:\UTE HK7\ĐA2\YOLO11_Nano_VSCode_Local, nếu code của bạn
vẫn nằm trong thư mục con cùng tên như ảnh trước, chạy:

```powershell
cd .\YOLO11_Nano_VSCode_Local
python run_local.py check
```

Nếu Terminal đã đứng tại thư mục có run_local.py thì chạy thẳng lệnh check.
Dùng python của môi trường đã nhận CUDA. Nếu chọn interpreter trong VS Code,
chọn executable bạn đã cung cấp:
C:\Users\Windows 11\AppData\Local\Programs\Python\Python312\python.exe

Sau check thành công, nên bắt đầu batch 4 theo lượt train cũ của bạn. Sửa trong
local_config.yaml:

```yaml
batch: 4
device: '0'
workers: 0
```

Rồi chạy:

```powershell
python run_local.py train
```

Nếu thiếu VRAM thì giảm batch xuống 2. Dataset vẫn trỏ tới file thermal.yaml
ở vị trí bạn đã điền; check sẽ chỉ ra đường dẫn train/val bị thiếu nếu có.

## Sau train

```powershell
python run_local.py eval
python run_local.py pack
```

Gửi lại ZIP do pack tạo. Giữ cùng môi trường thư viện khi train baseline/uib/
scdown/nano để so sánh. Tránh chạy requirements cũ ghim 8.3.221 nếu muốn tiếp
tục dùng môi trường 8.4.50 hiện tại.

## Phạm vi kiểm tra

Đã chạy bốn model forward/backward, train một epoch dữ liệu giả lập, nạp lại
checkpoint, đánh giá và xuất ONNX opset 12; đối chiếu với ONNX Runtime thành công.
Môi trường kiểm tra: Linux Python 3.12, torch 2.11.0+cpu, Ultralytics 8.4.50.
Chưa trực tiếp chạy trên GPU Windows hoặc dataset thật của bạn. Những phép thử
này xác nhận chức năng, không phải kết quả độ chính xác hoặc FPS thực tế.
