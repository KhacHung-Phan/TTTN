# Train YOLO11 Nano trong VS Code local

Đây là bản local của mô hình YOLO11n dùng UIBLite + SCDown đã tạo trước đó.
SCDown ở layer 5/7, C3k2UIB ở 13/19; giữ P3/P4/P5, SPPF, C2PSA. Chưa có trọng
số đã train trên dữ liệu thật của bạn. Các bản đối chứng baseline/uib/scdown
vẫn được giữ. Máy mở VS Code dùng để train; Jetson Nano dùng để triển khai sau.

## 1 Mở thư mục và tạo môi trường

Giải nén ZIP, chọn File → Open Folder, mở YOLO11_Nano_VSCode_Local có file
run_local.py. Mở Terminal → New Terminal. Dùng Python 3.10–3.12 trên Windows.
Các lệnh dưới dành cho PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Nếu python trỏ tới bản khác, có thể dùng Python 3.12 đã cài:
`py -3.12 -m venv .venv`. PyTorch 2.5.1 không có wheel Python 3.13.

## 2 Cài thư viện

Nếu máy có GPU NVIDIA được PyTorch 2.5.1 hỗ trợ, cài bản CUDA 11.8:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements_local.txt
```

Nếu chỉ dùng CPU, thay lệnh cài torch bằng:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements_local.txt
```

Chọn Ctrl+Shift+P → Python: Select Interpreter → Python trong .venv vừa tạo.
Lệnh check ở bước 5 sẽ in GPU và CUDA để xác nhận khả năng chạy thực tế.
GPU quá mới có thể cần điều chỉnh phiên bản PyTorch theo GPU cụ thể. Không cài
bộ thư viện train này lên Jetson Nano JetPack 4.

## 3 Thay đường dẫn dataset

Mở local_config.yaml, sửa dòng:

```yaml
data_yaml: 'D:/datasets/drone/data.yaml'
```

Ví dụ YAML của bạn nằm ở E:\DoAn2\dataset\data.yaml thì thay bằng:

```yaml
data_yaml: 'E:/DoAn2/dataset/data.yaml'
```

Đây phải là đường dẫn tới FILE data.yaml, không phải thư mục hay file ZIP.
Dùng dấu / và nháy đơn như mẫu; đường dẫn có khoảng trắng vẫn dùng được.
Nếu data.yaml có sẵn đã đúng, đây là dòng duy nhất cần đổi trong bộ kit.

### Nội dung data.yaml của dataset

Nếu YAML còn đường dẫn Colab cũ hoặc bạn chưa có YAML, dùng mẫu phù hợp:

| Thành phần | Kiểu images/train | Kiểu train/images |
|---|---|---|
| Ảnh train | D:/datasets/drone/images/train | D:/datasets/drone/train/images |
| Nhãn train | D:/datasets/drone/labels/train | D:/datasets/drone/train/labels |
| Ảnh val | D:/datasets/drone/images/val | D:/datasets/drone/valid/images |
| Nhãn val | D:/datasets/drone/labels/val | D:/datasets/drone/valid/labels |

Kiểu images/train dùng data.yaml:

```yaml
path: 'D:/datasets/drone'
train: images/train
val: images/val
names:
  0: fire
  1: human
  2: smoke
```

Kiểu train/images, thường gặp khi xuất từ Roboflow:

```yaml
path: 'D:/datasets/drone'
train: train/images
val: valid/images
names:
  0: fire
  1: human
  2: smoke
```

Tên và thứ tự ba lớp trên CHỈ LÀ VÍ DỤ. Giữ đúng names theo ID nhãn dataset của
bạn, kể cả khi có số lớp khác. Model tự lấy số lớp; không cần sửa nc trong model.
Nhãn YOLO detection có dòng class_id x_center y_center width height, tọa độ 0–1,
và tên file nhãn khớp tên ảnh. Không thêm test nếu chưa có tập test độc lập.

Nếu train/val là đường dẫn tương đối, chúng tính từ path; nếu không có path,
tính từ thư mục chứa data.yaml. path tương đối cũng tính từ thư mục chứa YAML.
Bộ chạy tạo bản YAML với đường dẫn tuyệt đối để Ultralytics đọc đúng, giữ nguyên
YAML gốc. Các đường dẫn kiểu ../train/images, split dạng danh sách và file TXT
danh sách ảnh được chấp nhận khi các đường dẫn tương ứng tồn tại.

## 4 Thiết lập train

Trong local_config.yaml:

```yaml
variant: nano
epochs: 100
imgsz: 640
batch: 8
device: auto
workers: 0
```

auto dùng GPU nếu PyTorch nhận CUDA, ngược lại CPU. Đặt device: '0' để yêu cầu
GPU và dừng khi chưa thấy CUDA. workers=0 là điểm bắt đầu thuận tiện trên Windows.
Giảm batch xuống 4/2 nếu thiếu VRAM; giữ cùng thiết lập khi đối chứng.
Mặc định tải yolo11n.pt ở lần đầu cho các trọng số tương thích; khối mới khởi tạo
ngẫu nhiên. pretrained: 'none' cho phép train từ đầu; dùng nhất quán khi so sánh.

## 5 Kiểm tra rồi train

```powershell
.\.venv\Scripts\python.exe run_local.py check
.\.venv\Scripts\python.exe run_local.py train
```

check xác nhận đường dẫn train/val, tên lớp và trạng thái CUDA, chưa kiểm tra
toàn bộ ảnh/nhãn; loader sẽ kiểm tra nhãn khi train. Kết quả lưu trong runs/train.
Script ghi lại đường dẫn run thực tế khi thư viện tự tăng số thứ tự tên run.
Có thể nhấn F5 và chọn Check dataset and GPU hoặc Train YOLO11 Nano trong VS Code.

Muốn chỉ kiểm tra đường dẫn và in lệnh:

```powershell
.\.venv\Scripts\python.exe run_local.py train --dry-run
```

## 6 Đánh giá và gửi ZIP kết quả

```powershell
.\.venv\Scripts\python.exe run_local.py eval
.\.venv\Scripts\python.exe run_local.py pack
```

Các lệnh này dùng lượt train hoàn tất gần nhất. Gửi file *_send_back.zip do lệnh
pack in ra. ZIP chứa metrics, đồ thị và best.pt; không sao chép cả dataset.
Để dùng lượt cụ thể, thêm --run "runs/train/nano_s42". Nếu có test độc lập và đã
chọn cấu hình bằng validation, dùng eval --split test. Xuất ONNX bằng
run_local.py export; đọc JETSON_NANO.md khi tới bước triển khai.

## 7 Chạy đối chứng

```powershell
.\.venv\Scripts\python.exe run_local.py train --variant baseline
.\.venv\Scripts\python.exe run_local.py train --variant uib
.\.venv\Scripts\python.exe run_local.py train --variant scdown
```

Mỗi lệnh chạy một lượt riêng với cùng local_config. Có thể chạy nano và baseline
trước; uib/scdown giúp tách tác dụng từng kỹ thuật. Chia dữ liệu theo video/phiên
quay khi ảnh liên quan; dùng val để chọn phương án và test cho kết quả cuối.

## 8 Kiểm chứng và nguồn

VALIDATION.md ghi kiểm chứng model trước; LOCAL_VALIDATION.md ghi kiểm chứng
launcher local mới. Chưa chạy Windows GPU hay TensorRT Nano trong môi trường tạo
kit. LEARNING_GUIDE_VI.md nêu các kiến thức học gắn với từng phép thử.

PyTorch: https://pytorch.org/get-started/previous-versions/
VS Code: https://code.visualstudio.com/docs/python/environments
Ultralytics: https://github.com/ultralytics/ultralytics/tree/v8.3.221
