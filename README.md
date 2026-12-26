# Hệ thống Nhận diện và Chấm phiếu Trắc nghiệm THPT 2025

Đồ án môn học **Xử lý ảnh**

**Nhóm thực hiện:**
- Trịnh Minh Vũ - 745102118
- Hoàng Như Yến - 745102119

## 1. Chức năng
- Đọc số báo danh, mã đề và đáp án từ ảnh chụp hoặc ảnh scan phiếu trả lời.
  - Phần I: 40 câu nhiều lựa chọn.
  - Phần II: 8 câu Đúng/Sai (32 ý).
  - Phần III: 6 câu trả lời ngắn.
- Phát hiện trường hợp tô nhiều ô, bỏ trống hoặc không chắc chắn.
- Chấm một hoặc nhiều ảnh trên giao diện web, hoặc chấm cả thư mục.
- Xuất kết quả ra `.json`, `.csv` và ảnh đánh dấu.
- Đối chiếu độ chính xác khi có tệp Ground Truth.

## 2. Cấu trúc thư mục
- `app.py`: Giao diện web (Streamlit).
- `ma_nguon/xu_ly_anh.py`: Thuật toán xử lý ảnh.
- `kiem_thu_hang_loat.py`: Chạy kiểm thử hàng loạt và đánh giá độ chính xác.
- `requirements.txt`: Các thư viện cần thiết.
- `du_lieu/tap_test/`: Ảnh kiểm thử (tự tạo trên máy, không đưa lên GitHub).
- `ket_qua/`: Kết quả đầu ra (tự sinh khi chạy, không đưa lên GitHub).

## 3. Cài đặt và chạy
1. Bấm **Code → Download ZIP** rồi giải nén.
2. Mở Terminal tại thư mục chứa `app.py`.
3. Cài đặt thư viện (lần đầu):
   ```bash
   pip install -r requirements.txt
   ```
4. Chạy giao diện web:
   ```bash
   python -m streamlit run app.py
   ```
   Nếu máy dùng lệnh `py`, thay `python` bằng `py`.

## 4. Chạy hàng loạt
```bash
python kiem_thu_hang_loat.py --input du_lieu/tap_test --output ket_qua
```
Thêm `--ground-truth tep.json` nếu muốn đánh giá độ chính xác.

## 5. Quy trình xử lý ảnh
1. Nắn phiếu theo các vạch định vị ở 4 góc.
2. Căn lại theo lưới ô tròn (Hough Circle và Homography).
3. Kiểm tra bố cục, từ chối phiếu sai mẫu.
4. Tiền xử lý: ảnh xám, CLAHE, lọc Gaussian, nhị phân hóa thích nghi.
5. Đo độ đậm từng ô và kết luận đáp án.

## 6. Tham số
- `preprocess_mode`: `clahe_gaussian` (mặc định), `gaussian` hoặc `goc`.
- `fill_threshold`: Ngưỡng xác định ô được tô, mặc định `0.22`. Giảm khi nét chì nhạt, tăng khi giấy nhiều vết bẩn.
- `double_mark_ratio`: Ngưỡng phát hiện tô nhiều ô, mặc định `0.78`.

## 7. Màu khung trên ảnh kết quả
- **Xanh**: Nhận diện hợp lệ.
- **Đỏ**: Tô nhiều ô. Ở Phần III, cả câu được khoanh đỏ nếu có một cột tô nhiều ô.
- **Vàng**: Không chắc chắn, cần kiểm tra lại.

## 8. Định dạng Ground Truth
```json
[
  {
    "org": "phieu_01.jpg",
    "sbd": "012345",
    "mdt": "101",
    "res": {
      "fc": { "1": [0], "2": [1] },
      "tf": { "1": [0], "2": [1] },
      "dg": { "1": "-1,5", "2": "12" }
    }
  }
]
```
- `fc`: Phần I, câu 1–40 (`0`: A, `1`: B, `2`: C, `3`: D).
- `tf`: Phần II, ý 1–32 ứng với câu 1a đến 8d (`0`: Đúng, `1`: Sai).
- `dg`: Phần III, câu 1–6.

## 9. Hạn chế
- Chỉ hỗ trợ một mẫu phiếu THPT 2025.
- Ảnh mờ, lóa sáng hoặc bị cắt mép có thể cho kết quả sai.
