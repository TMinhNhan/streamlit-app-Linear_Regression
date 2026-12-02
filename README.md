# Dự báo nhu cầu bán hàng – Giao diện mô phỏng Streamlit

Giao diện web nạp gói mô hình hồi quy tuyến tính đa biến trên thang log đã huấn luyện trong notebook `Mo_phong_Confirm(v3)_DaSua.ipynb` để trực quan hóa kết quả dự báo năm 2019, giải thích phép tính `β × x`, xem bảng kiểm định và tra cứu hệ số mô hình.

Ứng dụng **chỉ nạp mô hình đã lưu (`.joblib`) để suy luận và minh họa**, không huấn luyện lại trên web.

## Cấu trúc thư mục thực tế của dự án

```text
CODE_DO_AN_1/
├── app/
│   ├── app.py                          # mã giao diện Streamlit
│   ├── requirements.txt                # thư viện (đã ghim khớp BƯỚC 11.1)
│   └── README.md
├── models/
│   └── demand_model_bundle.joblib      # file do BƯỚC 11.1 của notebook tự tạo ra
├── notebook/
│   └── Mo_phong_Confirm(v3)_DaSua.ipynb
└── data/
    └── train.csv                       # chỉ dùng để chạy notebook, KHÔNG cần đưa lên web
```

> **Cơ chế tự tìm tệp mô hình của `app.py`:** ứng dụng kiểm tra lần lượt:
> 1. Biến môi trường `MODEL_PATH` (nếu có đặt).
> 2. `app/models/demand_model_bundle.joblib` (nếu bạn chỉ triển khai riêng thư mục `app/`).
> 3. `../models/demand_model_bundle.joblib` (cấu trúc mặc định của `CODE_DO_AN_1/`).

## Chạy thử trên máy (Windows)

### Cách A — Chạy trực tiếp bằng môi trường Anaconda/Python đã chạy notebook (nhanh nhất)

Mở Terminal / Anaconda Prompt tại thư mục dự án:

```powershell
cd D:\DoAn1\CODE_DO_AN_1
streamlit run app\app.py
```

*(Hoặc `cd D:\DoAn1\CODE_DO_AN_1\app` rồi chạy `streamlit run app.py` — cả hai cách đều tự nhận diện tệp `models/demand_model_bundle.joblib`.)*

### Cách B — Chạy trong môi trường ảo riêng (`.venv`)

```powershell
cd D:\DoAn1\CODE_DO_AN_1\app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Trình duyệt tự mở tại http://localhost:8501. Nếu lần đầu Streamlit hỏi email, bấm Enter để bỏ qua.

## Đưa lên Internet bằng Streamlit Community Cloud

### Cách 1 (Khuyến nghị) — Đẩy nguyên thư mục `CODE_DO_AN_1/` lên GitHub

Ưu điểm: không phải chép tay tệp `.joblib` sau mỗi lần chạy lại notebook.

1. Tạo repository GitHub và đưa các thư mục `app/`, `models/` (bắt buộc có `models/demand_model_bundle.joblib`) và `notebook/` lên repo. Có thể bỏ qua `data/train.csv` để repo gọn nhẹ.
2. Vào https://share.streamlit.io, đăng nhập GitHub → chọn **Create app**.
3. Chọn repository, nhánh (`main`), và đặt **Main file path** là:
   ```text
   app/app.py
   ```
   *(Streamlit Cloud tự động đọc `app/requirements.txt` nằm cùng thư mục với `app.py`.)*
4. Mở **Advanced settings**, chọn **Python 3.14** (khớp Python `3.14.6` lúc lưu mô hình; nếu giao diện chưa hiển thị 3.14 thì chọn phiên bản mới nhất có sẵn như 3.13/3.12), rồi bấm **Deploy**.

### Cách 2 — Chỉ đẩy riêng thư mục `app/` lên GitHub

1. Chép `models/demand_model_bundle.joblib` vào bên trong thư mục `app/models/demand_model_bundle.joblib`.
2. Đưa nội dung thư mục `app/` (`app.py`, `requirements.txt`, `README.md`, `models/demand_model_bundle.joblib`) lên repository GitHub.
3. Trên Streamlit Community Cloud, đặt **Main file path** là `app.py`, chọn **Python 3.14** trong *Advanced settings*, rồi bấm **Deploy**.

## Cập nhật mô hình sau khi sửa notebook

1. Mở `notebook/Mo_phong_Confirm(v3)_DaSua.ipynb` và bấm **Restart Kernel & Run All** để BƯỚC 11.1 ghi đè `models/demand_model_bundle.joblib` và BƯỚC 11.2 kiểm chứng báo `True` toàn bộ.
2. Đối chiếu 4 dòng phiên bản in ra ở cuối BƯỚC 11.1 (`scikit-learn`, `pandas`, `numpy`, `joblib`) với `app/requirements.txt`.
3. Nếu triển khai theo *Cách 2*, chép tệp `.joblib` mới vào `app/models/`.
4. Commit và push lên GitHub — Streamlit Community Cloud sẽ tự cập nhật.

## Mở rộng tùy chọn: vẽ nối liền chuỗi lịch sử 2015–2018

`app.py` đã hỗ trợ sẵn khóa tùy chọn `lich_su` (DataFrame gồm các cột `Year`, `Month`, `YearMonth`, `Category`, `Item_Count` trích từ bảng `data`). Nếu muốn Tab 1 hiển thị thêm đường thực tế 2015–2018 và phần trăm tăng trưởng so với 2018 trên thẻ chỉ số, chỉ cần thêm dòng sau vào từ điển `goi_mo_hinh` ở BƯỚC 11.1 của notebook rồi chạy lại:

```python
"lich_su": data[["Year", "Month", "YearMonth", "Category", "Item_Count"]].copy(),
```

## Lưu ý học thuật & kỹ thuật

- **Khớp phiên bản thư viện:** `scikit-learn`, `pandas`, `numpy`, `joblib` trên web phải trùng phiên bản lúc lưu mô hình (xem mục *Phiên bản thư viện & Nguồn mô hình* ở thanh bên).
- **Bản chất dự báo 2019:** là ngoại suy ngoài giai đoạn huấn luyện (2015–2018) và chưa có số thực đối chiếu; bảng ở tab *Độ chính xác* là kết quả kiểm định lịch sử tham khảo (Pha 1), không phải sai số đo trực tiếp trên năm 2019.
- **Định nghĩa biến mục tiêu:** `Item_Count` là số dòng sản phẩm xuất hiện trong đơn hàng, không phải số lượng hàng hóa bán ra (`Quantity`).
