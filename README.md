# Dự báo nhu cầu bán hàng – Streamlit

Ứng dụng web nạp mô hình hồi quy tuyến tính đa biến (đã huấn luyện trong notebook) và dự báo nhu cầu theo tháng, theo danh mục.
Ứng dụng **chỉ dự báo**, không huấn luyện lại.

## Cấu trúc thư mục

```
streamlit_app/
├── app.py                              # mã ứng dụng
├── requirements.txt                    # thư viện (đã ghim phiên bản)
├── README.md
└── models/
    └── demand_model_bundle.joblib      # file do BƯỚC 11 của notebook tạo ra
```

## Chạy thử trên máy (Windows)

```
cd streamlit_app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Trình duyệt tự mở tại http://localhost:8501. Nếu lần đầu Streamlit hỏi email, bấm Enter để bỏ qua.

## Đưa lên Internet bằng Streamlit Community Cloud

1. Đưa thư mục lên một repository GitHub, **kèm cả file `models/demand_model_bundle.joblib`** (file chỉ vài chục KB). Không cần đưa file dữ liệu `train.csv`.
2. Vào https://share.streamlit.io, đăng nhập bằng GitHub, chọn *Create app*.
3. Chọn repository, nhánh, và *Main file path* là `app.py`.
4. Mở *Advanced settings*, chọn **Python 3.12** (phiên bản đã kiểm tra), rồi bấm *Deploy*.

## Cập nhật mô hình

Chạy lại notebook → chép file `.joblib` mới đè lên `models/demand_model_bundle.joblib` → commit và push lên GitHub. Ứng dụng tự cập nhật.

## Lưu ý quan trọng

- Phiên bản `scikit-learn`, `pandas`, `numpy`, `joblib` trên web phải **trùng** phiên bản lúc lưu mô hình (notebook in ra ở BƯỚC 11.1). Nếu khác, app sẽ cảnh báo ở thanh bên hoặc báo lỗi khi nạp mô hình.
- Dự báo năm sau dữ liệu là ngoại suy và không có số thực để kiểm tra.
