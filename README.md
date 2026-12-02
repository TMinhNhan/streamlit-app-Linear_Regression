# Dự báo nhu cầu bán hàng – Giao diện mô phỏng Streamlit

Giao diện web nạp gói mô hình hồi quy tuyến tính đa biến trên thang log đã huấn luyện trong notebook `Mo_phong_Confirm(v3)_DaSua.ipynb` để trực quan hóa chuỗi lịch sử 2015–2018 nối liền dự báo 2019 (kèm khoảng dao động tham khảo xấp xỉ `±1.96σ`), giải thích phép tính `β × x`, kiểm chứng Thực tế vs Dự báo & Phần dư trên tập Test, so sánh với Baseline (cùng kỳ năm trước) và tra cứu hệ số mô hình.

Ứng dụng **chỉ nạp mô hình đã lưu (`.joblib`) để suy luận và minh họa**, không huấn luyện lại trên web.

## Cấu trúc thư mục thực tế trên máy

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
> 2. `demand_model_bundle.joblib` nằm **cùng cấp trực tiếp** cạnh `app.py` (khi deploy repo phẳng).
> 3. `models/demand_model_bundle.joblib` nằm trong thư mục `models/` cạnh `app.py`.
> 4. `../models/demand_model_bundle.joblib` (cấu trúc mặc định của `CODE_DO_AN_1/`).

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

### Cách 1 — Đẩy repo phẳng riêng cho web (gọn nhẹ)

Đặt 4 tệp nằm **cùng cấp** ở thư mục gốc repository GitHub:

```text
<tên-repo>/
├── app.py
├── requirements.txt
├── README.md
└── demand_model_bundle.joblib
```

1. Trên https://share.streamlit.io → **Create app**, chọn repo, nhánh `main`, đặt **Main file path** là `app.py`.
2. Mở **Advanced settings**, chọn **Python 3.14** (hoặc phiên bản mới nhất có sẵn như 3.13/3.12), rồi bấm **Deploy**.

### Cách 2 — Đẩy nguyên cấu trúc `CODE_DO_AN_1/` lên GitHub

Ưu điểm: không phải chép tay tệp `.joblib` sau mỗi lần chạy lại notebook.

1. Đưa các thư mục `app/`, `models/` (chỉ cần `models/demand_model_bundle.joblib`) và `notebook/` lên repo. **Không đẩy** `data/train.csv` và các tệp sao lưu (`*_backup.*`).
2. Trên Streamlit Community Cloud, đặt **Main file path** là `app/app.py` (Streamlit tự đọc `app/requirements.txt`), chọn **Python 3.14**, rồi bấm **Deploy**.

> **Lưu ý tránh nạp nhầm mô hình cũ:** chỉ giữ **một** tệp `demand_model_bundle.joblib` duy nhất trên repo (không để trùng vừa ở gốc/cùng cấp `app.py` vừa ở `models/`).

## Cập nhật mô hình sau khi sửa notebook

1. Mở `notebook/Mo_phong_Confirm(v3)_DaSua.ipynb` và bấm **Restart Kernel & Run All** để BƯỚC 11.1 ghi đè `models/demand_model_bundle.joblib` và BƯỚC 11.2 kiểm chứng báo `True` toàn bộ.
2. Đối chiếu 4 dòng phiên bản in ra ở cuối BƯỚC 11.1 (`scikit-learn`, `pandas`, `numpy`, `joblib`) với `app/requirements.txt`.
3. Đưa tệp `demand_model_bundle.joblib` mới (và `app.py` nếu có sửa) lên GitHub — Streamlit Community Cloud sẽ tự cập nhật.

## Các khóa phục vụ demo trong gói `.joblib` (BƯỚC 11.1)

Ngoài hai mô hình (`model`, `model_full`), bảng dự báo `forecast_2019`, bảng hệ số và bảng kiểm định hai vòng `eval_table`, gói `demand_model_bundle.joblib` còn đóng gói sẵn 4 khóa phục vụ trực quan hóa:

- `lich_su`: dữ liệu lịch sử 2015–2018 (144 dòng) để vẽ nối liền với dự báo 2019 và tính `%` so với năm 2018.
- `test_predictions`: bảng Thực tế vs Dự báo và phần dư thang log của 36 điểm tập Test (BƯỚC 8.2 & 9.3).
- `baseline_compare`: bảng so sánh sai số giữa Hồi quy tuyến tính và cách dự báo cùng kỳ năm trước (BƯỚC 9.4).
- `sigma_log`: độ lệch chuẩn phần dư thang log tập Test (BƯỚC 9.3), dùng ước lượng khoảng dao động tham khảo `ŷ · exp(±1.96 · σ)`.

## Lưu ý học thuật & kỹ thuật

- **Khớp phiên bản thư viện:** `scikit-learn`, `pandas`, `numpy`, `joblib` trên web phải trùng phiên bản lúc lưu mô hình (xem mục *Phiên bản thư viện & Nguồn mô hình* ở thanh bên).
- **Bản chất dự báo 2019:** là ngoại suy ngoài giai đoạn huấn luyện (2015–2018) và chưa có số thực đối chiếu; kết quả kiểm định ở tab *Độ chính xác* và khoảng dao động `±1.96σ` chỉ mang tính tham khảo, không phải khoảng dự báo thống kê chính thức.
- **Định nghĩa biến mục tiêu:** `Item_Count` là số dòng sản phẩm xuất hiện trong đơn hàng, không phải số lượng hàng hóa bán ra (`Quantity`).
