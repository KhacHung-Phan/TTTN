# Kiểm tra phần chạy VS Code local

Kiến trúc model giữ nguyên bản UIBLite + SCDown đã kiểm tra trước đó, mô tả ở
VALIDATION.md. Bản local bổ sung run_local.py, local_config.yaml và lệnh ghi lại
thư mục train hoàn tất. README tập trung Windows PowerShell và VS Code.

Đã chạy 8 kiểm tra đường dẫn/lệnh trên Linux với Python 3.12:

- Layout images/train và images/val, có khoảng trắng trong đường dẫn.
- Layout train/images và valid/images với đường dẫn ../ tương đối.
- Đường dẫn tuyệt đối và tập test tùy chọn.
- Lỗi đường dẫn thiếu nêu đúng vị trí cần sửa.
- ID lớp không liên tục hoặc nc không khớp được phát hiện.
- Đường dẫn config tính từ vị trí file config.
- Lệnh train chuyển đúng variant/epochs/result-file, chế độ dry-run không train.
- Đánh giá/đóng gói dùng thư mục run hoàn tất đã ghi nhận, không đoán tên run.

YAML dataset gốc được giữ nguyên. Model tự lấy số lớp từ names của dataset.
Đã kiểm tra cú pháp Python/YAML/JSON trong gói. Chưa thực thi trên Windows hoặc
GPU local của người dùng; chưa có dữ liệu thật để đánh giá độ chính xác.

Chạy lại kiểm tra phần local sau khi cài PyYAML:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_local_paths.py -v
```

Các kiểm chứng train/ONNX trước đó vẫn chỉ là kiểm tra chức năng với dữ liệu giả
lập, không phải benchmark trên Windows GPU hoặc trên Jetson Nano.
