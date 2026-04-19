# Hướng dẫn chạy và so sánh thuật toán MCTS

Repository này chứa mã nguồn C++ chạy thực nghiệm cho các thuật toán MCTS và nhiều biến thể (UCT, MENTS, DENTS, VARDE, TENTS) với mục đích phân tích và tối ưu hóa việc ước lượng giá trị của node (Value Estimation) trong quá trình duyệt cây.

## 1. Yêu cầu hệ thống
- Trình biên dịch C++ hỗ trợ C++20 (Ví dụ: `g++`).
- Có cài đặt lệnh `make`.
- Môi trường Python 3+ kèm thư viện `matplotlib` (để dùng script vẽ biểu đồ `plot.py`).

**Lưu ý cực kỳ quan trọng:** Nếu bạn copy code này từ Windows qua Linux hoặc máy có kiến trúc khác, hãy dùng lệnh dọn rác biên dịch cũ trước khi chạy lệnh mới để tránh lỗi (như lỗi Memory Relocation / ImageBase):
```bash
make clean
```

## 2. Hướng dẫn chạy các Thuật toán theo từng Môi trường

Dự án cung cấp sẵn cấu hình trên **Makefile** cho 4 môi trường chính: **FrozenLake**, **Taxi**, **Sailing**, **Synthetic Tree (Stree)**.

Mỗi môi trường đều có 2 chế độ biên dịch cơ bản:
- **Run (`-run-`)**: Chạy thực nghiệm lấy kết quả đánh giá thuật toán. Thường chạy tự động 100 "runs", xuất ra file `.csv`.
- **Tune (`-tune-`)**: Dò siêu tham số (Hyperparameter tuning). Chạy qua nhiều bộ thông số để in ra kết quả.

Dưới đây là một số lệnh thường dùng nhất để chạy thực nghiệm lấy CSV:

### 2.1. Môi trường Taxi (So sánh đồng thời 4 Thuật toán)
Đây là script chuẩn bị chung cho việc đánh giá độ tốt xấp xỉ Node Value (chạy các thuật toán chung và compare).
```bash
make mcts-run-taxi
./mcts-run-taxi
```
-> *Sẽ tạo ra file: `results_taxi_4alg.csv`*

### 2.2. Môi trường FrozenLake
Bởi vì cấu hình của FrozenLake khá nhỏ, tác giả tách thành 2 file run riêng biệt cho 2 trường phái:
- **Chỉ khảo sát nhóm thuật toán UCT (UCT, Q4UCT):**
  ```bash
  make uct-run-frozenlake
  ./uct-run-frozenlake
  ```
- **Chỉ khảo sát nhóm Entropy-MCTS (MENTS, ERMENTS):**
  ```bash
  make ments-run-frozenlake
  ./ments-run-frozenlake
  ```
-> *Các file tạo ra là: `results_frozen_uct.csv` và `results_frozen_ments.csv`.*

### 2.3. Môi trường Sailing và Synthetic Tree
Chạy khảo sát thuật toán mặc định được setup bên trong code:
```bash
# Môi trường thuyền buồm
make mcts-run-sailing
./mcts-run-sailing

# Môi trường cây giả lập
make mcts-run-stree
./mcts-run-stree
```

## 3. Cách vẽ biểu đồ so sánh MCTS Node Value

Sau khi các lệnh `run` kết thúc, các thuật toán sẽ tự đánh giá Monte Carlo Return theo từng khoảng chu kỳ (trial intervals) lưu lại dưới định dạng CSV. File script `plot.py` sẽ phân tích các file CSV này và tính:
- Trung bình giá trị đánh giá (Mean Expected Return) của các runs.
- Độ lệch chuẩn tạo ra viền sai số khoảng tin cậy 95% (95% Confidence Interval - CI).

Cây có giá trị Node Value estimate càng tốt thì biểu đồ Mean sẽ càng hội tụ nhanh và hội tụ ở điểm có độ lớn cao nhất, đồng thời CI càng hẹp đi.

### Cách thực hiện (Chỉ cần chạy lệnh Terminal)

```bash
# Lệnh tổng quát
python3 plot.py --input <file_csv_đầu_vào> --output <nơi_lưu_ảnh.pdf> --title "<Tên tiêu đề hiển thị>"

# Ví dụ 1: So sánh thuật toán trên môi trường Taxi (đầu vào từ lệnh make mcts-run-taxi)
python3 plot.py --input results_taxi_4alg.csv --output plots/taxi_compare.pdf --title "Taxi MCTS Compare"

# Ví dụ 2: Vẽ đối chiếu cấu hình MENTS trên FrozenLake
python3 plot.py --input results_frozen_ments.csv --output plots/frozen_ments_compare.pdf --title "MENTS on FrozenLake"
```

- Mặc định ảnh Plot biểu đồ hình dải mây so sánh sẽ được lưu vào mục `plots/`.
- Terminal của bạn cũng sẽ in ra ngay **Bảng tóm tắt kết quả (Final checkpoint summary)** dạng Text chứa bảng thành tích (Mean & CI95) của từng thuật toán để bạn review sơ bộ mà không cần mở ảnh.
