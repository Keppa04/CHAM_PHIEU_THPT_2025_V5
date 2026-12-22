# Hệ thống Nhận diện và Chấm phiếu Trắc nghiệm THPT 2025 (Phiên bản V2)

Đồ án môn học **Xử lý ảnh** (Nhóm 2 sinh viên).

## 1. Cấu trúc thư mục dự án
- `app.py`: Giao diện Web tương tác (Streamlit) hỗ trợ tải nhiều ảnh, đối chiếu Ground Truth trực tiếp, phân biệt rõ hợp lệ / tô nhiều ô / trống / không chắc chắn, xem các bước tiền xử lý ảnh và tải về `output.json` / `.CSV`.
- `ma_nguon/xu_ly_anh.py`: Thuật toán xử lý ảnh cốt lõi (căn thẳng góc nghiêng theo cột vạch định vị mép phải, dò khung từng phần, tinh chỉnh cụm ô tròn, đo độ đậm kết hợp chuẩn hóa cục bộ, gán khung xanh / đỏ / vàng theo độ tin cậy).
- `kiem_thu_hang_loat.py`: Công cụ chạy kiểm thử hàng loạt có bắt lỗi từng ảnh, đồng bộ tham số với giao diện, xuất `tong_hop_kiem_thu.csv` và `chi_tiet_dap_an.csv`, đồng thời hỗ trợ đánh giá độ chính xác (tỷ lệ khớp đúng từng câu/ý và các chỉ số mức lựa chọn/nhãn) khi có tệp Ground Truth.
- `du_lieu/tap_test/`: Thư mục chứa tập ảnh phiếu kiểm thử và tệp `ground_truth_mau.json`.
- `ket_qua/`: Thư mục lưu kết quả đầu ra (`output.json`, các tệp `.csv` và ảnh đánh dấu).
- `requirements.txt`: Danh sách các thư viện Python cần thiết.

## 2. Hướng dẫn cài đặt và chạy chương trình
1. Giải nén tệp `.zip` ra một thư mục trên máy tính.
2. Mở thư mục `CHAM_PHIEU_THPT_2025_V2` (nơi chứa trực tiếp tệp `app.py` và `requirements.txt`).
3. Nhấn **chuột phải** vào khoảng trắng trong thư mục -> chọn **Open in Terminal** (hoặc **Mở trong Thiết bị đầu cuối**).
4. Cài đặt thư viện (1 lần đầu tiên):
   ```bash
   pip install -r requirements.txt
   ```
5. Khởi chạy giao diện Web chấm phiếu:
   ```bash
   python -m streamlit run app.py
   ```
   *(Nếu máy dùng lệnh `py` thay cho `python`, hãy thay `python` bằng `py`: `py -m streamlit run app.py`).*

## 3. Ý nghĩa tham số & màu khung trực quan
- **`preprocess_mode`**:
  - `clahe_gaussian`: Cân bằng độ tương phản cục bộ CLAHE kết hợp lọc Gaussian để giảm nhiễu hạt — phù hợp ảnh chụp/scan ánh sáng không đều.
  - `gaussian`: Lọc nhiễu Gaussian cơ bản — phù hợp ảnh scan tương đối đồng đều ánh sáng.
  - `goc`: Giữ nguyên ảnh mức xám gốc để đối chiếu.
- **`fill_threshold`**: Ngưỡng độ đậm để xác định một ô có được tô hay không. Mặc định 0.22 (đã hiệu chỉnh trên 4 phiếu thật). Giảm xuống khi nét chì rất nhạt, tăng lên khi giấy có nhiều vết bẩn/nhiễu nền.
- **`double_mark_ratio`**: Ngưỡng tỷ lệ độ đậm tương đối giữa các ô trong cùng một câu/ý để phát hiện trường hợp thí sinh tô nhiều ô hoặc xóa chưa sạch.
- **Màu khung trên ảnh kết quả**:
  - **Xanh**: Nhận diện hợp lệ / độ tin cậy cao.
  - **Đỏ**: Tô nhiều ô hoặc có lỗi/bất thường cần kiểm tra.
  - **Vàng**: Mức độ tin cậy thấp / không chắc chắn (cần rà soát lại).

## 4. Định dạng tệp Ground Truth (`.json`)
Tệp Ground Truth là một danh sách (`list`) các đối tượng khớp theo tên tệp ở trường `"org"`:
```json
[
  {
    "org": "phieu_01.jpg",
    "sbd": "012345",
    "mdt": "101",
    "res": {
      "fc": {
        "1": [0],
        "2": [1]
      },
      "tf": {
        "1": [0],
        "2": [1]
      },
      "dg": {
        "1": "-1,5",
        "2": "12"
      }
    }
  }
]
```
- `fc` (Phần I, câu `1`..`40`): danh sách chỉ số đáp án (`0`: A, `1`: B, `2`: C, `3`: D).
- `tf` (Phần II, ý `1`..`32` tương ứng Câu 1a..Câu 8d): danh sách chỉ số (`0`: Đúng, `1`: Sai).
- `dg` (Phần III, câu `1`..`6`): chuỗi giá trị số trích xuất (ví dụ `"-1,5"` hoặc `"12"`).


## Chạy hàng loạt từ dòng lệnh

```
python kiem_thu_hang_loat.py --input du_lieu/tap_test --output ket_qua [--ground-truth tep.json]
```

## Ghi chú kỹ thuật (phiên bản đã sửa lỗi)

- Phiếu được nắn theo 4 vạch đen ở 4 góc; nếu không tìm đủ sẽ có cảnh báo ở trường `warn` và dùng phương án dự phòng.
- Vị trí từng khối ô được bám lại theo các ô tròn dò được (Hough) nên không phụ thuộc hoàn toàn vào toạ độ cố định.
- SBD/Mã đề có chữ số in sẵn trong ô nên được chấm tương đối theo trung vị của cột.
- Phần III: cột bỏ trống xen giữa các ký tự được giữ chỗ bằng `_` và báo lỗi.
- Tệp Ground Truth lưu từ Notepad/Excel (có BOM) đọc được bình thường.
