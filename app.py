# -*- coding: utf-8 -*-
"""
Ứng dụng Streamlit: dự báo nhu cầu bán hàng theo tháng và danh mục
bằng hồi quy tuyến tính đa biến (mô hình log-linear).

Ứng dụng chỉ NẠP mô hình đã huấn luyện trong notebook (models/demand_model_bundle.joblib)
rồi dự báo, KHÔNG huấn luyện lại.

Chạy:  streamlit run app.py
"""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title="Dự báo nhu cầu bán hàng", page_icon="📈", layout="wide")

# ============================================================ Cấu hình
def tim_duong_dan_model() -> Path:
    """Tìm file .joblib theo thứ tự: biến môi trường MODEL_PATH -> app/models/ -> ../models/."""
    if os.environ.get("MODEL_PATH"):
        return Path(os.environ["MODEL_PATH"])
    thu_muc_app = Path(__file__).resolve().parent
    cac_ung_vien = [
        thu_muc_app / "demand_model_bundle.joblib",                    # cùng cấp trực tiếp với app.py (như repo của bạn)
        thu_muc_app / "models" / "demand_model_bundle.joblib",         # trong thư mục models/ cạnh app.py
        thu_muc_app.parent / "models" / "demand_model_bundle.joblib",  # cấu trúc CODE_DO_AN_1 trên máy
    ]
    for duong_dan in cac_ung_vien:
        if duong_dan.exists():
            return duong_dan
    return cac_ung_vien[1]


DUONG_DAN_MODEL = tim_duong_dan_model()

# Các khóa mà app thật sự cần trong gói mô hình (khớp BƯỚC 11 của notebook)
KHOA_BAT_BUOC = {"model_full", "scaler_full", "feature_columns", "train_years_full",
                 "time_origin_year", "forecast_2019", "coef_table_full", "eval_table", "thong_tin_vong"}

MAU_BIEU_DO = ["#1f77b4", "#7fb2dd", "#ff7f0e", "#ffbf80", "#2ca02c", "#8fd18f"]  # đậm = thực tế, nhạt = dự báo


# ============================================================ Nạp mô hình
@st.cache_resource(show_spinner="Đang nạp mô hình...")
def nap_goi_mo_hinh(duong_dan: str, dau_thoi_gian: float):
    """Nạp gói mô hình một lần duy nhất. `dau_thoi_gian` đổi khi file được thay mới nên bộ nhớ đệm tự làm mới."""
    return joblib.load(duong_dan)


if not DUONG_DAN_MODEL.exists():
    st.error(
        f"Không tìm thấy file mô hình: `{DUONG_DAN_MODEL}`.\n\n"
        "Hãy chạy notebook `Mo_phong_Confirm(v3)_DaSua.ipynb` (BƯỚC 11) để tạo file "
        "`models/demand_model_bundle.joblib` (ngang cấp thư mục `app/`), hoặc đặt file đó vào "
        "`app/models/demand_model_bundle.joblib` nếu triển khai riêng thư mục `app/`."
    )
    st.stop()

try:
    goi = nap_goi_mo_hinh(str(DUONG_DAN_MODEL), DUONG_DAN_MODEL.stat().st_mtime)
except Exception as loi:  # file hỏng hoặc khác phiên bản thư viện
    st.error("Không đọc được file mô hình. Nguyên nhân thường gặp: phiên bản `scikit-learn`, `pandas`, `numpy` "
             "trên máy chạy app khác với lúc lưu mô hình. Hãy cài đúng phiên bản ghi trong `requirements.txt`.")
    st.exception(loi)
    st.stop()

thieu = KHOA_BAT_BUOC - set(goi.keys())
if thieu:
    st.error(f"File mô hình thiếu các khóa: {sorted(thieu)}. Hãy chạy lại BƯỚC 11 của notebook.")
    st.stop()

# ============================================================ Dữ liệu dùng chung
NAM_CUOI = int(max(goi["train_years_full"]))      # năm cuối có dữ liệu (2018)
NAM_DU_BAO = NAM_CUOI + 1                         # năm dự báo (2019)
COT = list(goi["feature_columns"])
DANH_MUC = sorted(goi["forecast_2019"]["Category"].unique())
LICH_SU = goi.get("lich_su")                      # tùy chọn: có thì app vẽ thêm lịch sử và so với năm trước

bang_du_bao = goi["forecast_2019"].copy()
pivot_lam_tron = bang_du_bao.pivot(index="Month", columns="Category", values="Du_bao_2019")
pivot_so_thuc = bang_du_bao.pivot(index="Month", columns="Category", values="Du_bao_2019_chua_lam_tron")
pivot_lam_tron.index.name = pivot_so_thuc.index.name = "Tháng"

tong_nam_cuoi = None
if LICH_SU is not None:
    ls = LICH_SU.copy()
    tong_nam_cuoi = ls[ls["Year"] == NAM_CUOI].groupby("Category")["Item_Count"].sum()


def ten_thanh_phan(ten: str) -> str:
    """Đổi tên biến kỹ thuật sang tên dễ đọc."""
    if ten == "Intercept":
        return "Mức nền (β0)"
    if ten == "Time_Idx":
        return "Xu hướng thời gian (đã chuẩn hóa)"
    if ten.startswith("Month_"):
        return f"Tháng {ten.split('_')[1]}"
    if ten.startswith("Category_"):
        return "Danh mục: " + ten.split("_", 1)[1]
    return ten


def du_bao_mot_thang(thang: int, danh_muc: str):
    """Dự báo cho một tháng của năm dự báo bằng MÔ HÌNH ĐẦY ĐỦ; trả về cả bảng phân rã β × x."""
    mo_hinh, bo_chuan_hoa = goi["model_full"], goi["scaler_full"]
    time_idx = (NAM_DU_BAO - goi["time_origin_year"]) * 12 + thang - 1
    z = float(bo_chuan_hoa.transform(pd.DataFrame({"Time_Idx": [time_idx]}))[0, 0])

    x = pd.DataFrame(0.0, index=[0], columns=COT)
    x.loc[0, "Time_Idx"] = z
    if f"Month_{thang}" in COT:                   # tháng 1 là nhóm gốc nên không có cột
        x.loc[0, f"Month_{thang}"] = 1.0
    if f"Category_{danh_muc}" in COT:             # Furniture là nhóm gốc nên không có cột
        x.loc[0, f"Category_{danh_muc}"] = 1.0

    ln_du_bao = float(mo_hinh.predict(x)[0])
    bang = pd.DataFrame({
        "Biến": ["Intercept"] + COT,
        "x": [1.0] + [float(v) for v in x.iloc[0]],
        "β": [float(mo_hinh.intercept_)] + [float(b) for b in mo_hinh.coef_],
    })
    bang["β × x"] = bang["x"] * bang["β"]
    bang = bang[bang["x"] != 0].copy()            # biến có x = 0 không đóng góp nên bỏ khỏi bảng
    bang["exp(β × x)"] = np.exp(bang["β × x"])
    bang.insert(0, "Thành phần", bang["Biến"].map(ten_thanh_phan))
    return float(np.exp(ln_du_bao)), ln_du_bao, time_idx, z, bang.drop(columns="Biến")


# ============================================================ Thanh bên
with st.sidebar:
    st.header("Về ứng dụng")
    st.write("Dự báo số lượt sản phẩm bán ra mỗi tháng theo danh mục bằng **hồi quy tuyến tính đa biến** "
             "trên thang log: `ln(y) = β0 + β1·Thời gian + β·Tháng + β·Danh mục`.")
    st.caption(f"Mô hình đầy đủ học từ dữ liệu {min(goi['train_years_full'])}–{NAM_CUOI}. "
               f"Mô hình kiểm định: {goi['thong_tin_vong']}.")

    luc_luu = goi.get("phien_ban_thu_vien", {})
    hien_tai_ml = {
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    khac = {k: (luc_luu[k], v) for k, v in hien_tai_ml.items() if luc_luu.get(k) and luc_luu[k] != v}
    if khac:
        st.warning("Phiên bản thư viện khác lúc lưu mô hình: " +
                   "; ".join(f"{k} (lúc lưu {a}, đang chạy {b})" for k, (a, b) in khac.items()))

    hien_tai_hien_thi = {
        "python": sys.version.split()[0],
        **hien_tai_ml,
        "streamlit": st.__version__,
    }
    with st.expander("Phiên bản thư viện & Nguồn mô hình"):
        st.caption(f"Tệp đang nạp: `{DUONG_DAN_MODEL.name}` (`{DUONG_DAN_MODEL.parent.name}/`)")
        st.dataframe(pd.DataFrame({"Lúc lưu mô hình": pd.Series(luc_luu),
                                   "Đang chạy": pd.Series(hien_tai_hien_thi)}).fillna("—"))

# ============================================================ Nội dung chính
st.title("📈 Dự báo nhu cầu bán hàng")
st.warning(
    f"**Lưu ý:** dự báo {NAM_DU_BAO} là **ngoại suy** và chưa có số thực để kiểm tra. "
    "Độ chính xác chỉ tham khảo từ kết quả kiểm định ở tab *Độ chính xác*. "
    "`Item_Count` là số dòng sản phẩm trong đơn hàng, không phải số lượng đơn vị hàng."
)

tab_du_bao, tab_giai_thich, tab_chinh_xac, tab_mo_hinh = st.tabs(
    [f"Dự báo {NAM_DU_BAO}", "Giải thích một dự báo", "Độ chính xác", "Mô hình"])

# ------------------------------------------------------------ Tab 1: Dự báo cả năm
with tab_du_bao:
    st.subheader(f"Tổng nhu cầu dự báo năm {NAM_DU_BAO}")
    cot_metric = st.columns(len(DANH_MUC) + 1)
    tong_tat_ca = float(pivot_so_thuc.to_numpy().sum())
    delta_tat_ca = None
    if tong_nam_cuoi is not None:
        delta_tat_ca = f"{(tong_tat_ca / float(tong_nam_cuoi.sum()) - 1) * 100:+.1f}% so với {NAM_CUOI}"
    cot_metric[0].metric("Tất cả danh mục", f"{tong_tat_ca:,.0f}", delta=delta_tat_ca)
    for cot_, dm in zip(cot_metric[1:], DANH_MUC):
        tong = float(pivot_so_thuc[dm].sum())
        delta = None
        if tong_nam_cuoi is not None and dm in tong_nam_cuoi.index:
            delta = f"{(tong / float(tong_nam_cuoi[dm]) - 1) * 100:+.1f}% so với {NAM_CUOI}"
        cot_.metric(dm, f"{tong:,.0f}", delta=delta)

    st.subheader("Bảng dự báo theo tháng")
    bang_hien_thi = pivot_lam_tron.copy()
    bang_hien_thi["Tổng tháng"] = bang_hien_thi.sum(axis=1)
    st.dataframe(bang_hien_thi)
    st.caption(
        f"Số liệu từng tháng đã làm tròn về số nguyên để dễ đọc; tổng cả năm ở thẻ chỉ số phía trên "
        f"({tong_tat_ca:,.1f} → {tong_tat_ca:,.0f}) cộng từ giá trị thực chưa làm tròn để tránh sai số tích lũy."
    )

    if LICH_SU is not None:
        st.subheader(f"Lịch sử {min(goi['train_years_full'])}–{NAM_CUOI} và dự báo {NAM_DU_BAO}")
        thuc_te = ls.assign(YearMonth=pd.to_datetime(ls["YearMonth"])).pivot(
            index="YearMonth", columns="Category", values="Item_Count")
        thuc_te.columns = [f"{c} (thực tế)" for c in thuc_te.columns]
        du_bao_ngay = pivot_so_thuc.copy()
        du_bao_ngay.index = pd.to_datetime(pd.DataFrame({"year": NAM_DU_BAO, "month": pivot_so_thuc.index, "day": 1}))
        du_bao_ngay.columns = [f"{c} (dự báo)" for c in du_bao_ngay.columns]
        ghep = pd.concat([thuc_te, du_bao_ngay]).sort_index()
        ghep = ghep[[f"{c} ({loai})" for c in DANH_MUC for loai in ("thực tế", "dự báo")]]
        st.line_chart(ghep, color=MAU_BIEU_DO[:len(ghep.columns)] if len(ghep.columns) <= len(MAU_BIEU_DO) else None)
    else:
        st.subheader(f"Đường dự báo {NAM_DU_BAO} theo danh mục")
        st.line_chart(pivot_so_thuc)
        st.caption(
            f"Biểu đồ hiển thị giá trị dự báo chưa làm tròn của 12 tháng năm {NAM_DU_BAO} theo từng danh mục. "
            "Nếu muốn vẽ nối liền chuỗi lịch sử, có thể bổ sung tùy chọn khóa `lich_su` vào gói `.joblib` (xem mục mở rộng trong `README.md`)."
        )

    csv = (bang_du_bao.rename(columns={"Month": "Tháng", "Category": "Danh mục",
                                       "Du_bao_2019": "Dự báo (làm tròn)",
                                       "Du_bao_2019_chua_lam_tron": "Dự báo (số thực)"})
           .drop(columns="Time_Idx").to_csv(index=False).encode("utf-8-sig"))
    st.download_button("Tải bảng dự báo (CSV)", data=csv, file_name=f"du_bao_{NAM_DU_BAO}.csv", mime="text/csv")

# ------------------------------------------------------------ Tab 2: Giải thích một dự báo
with tab_giai_thich:
    st.subheader("Mô hình tính ra một dự báo như thế nào?")
    c1, c2 = st.columns(2)
    thang = c1.selectbox("Tháng", list(range(1, 13)), index=10, format_func=lambda m: f"Tháng {m}", key="thang")
    danh_muc = c2.selectbox("Danh mục", DANH_MUC, index=min(1, len(DANH_MUC) - 1), key="danh_muc")

    gia_tri, ln_du_bao, time_idx, z, bang_phan_ra = du_bao_mot_thang(int(thang), danh_muc)

    st.metric(f"Dự báo {danh_muc}, tháng {thang}/{NAM_DU_BAO}", f"{gia_tri:,.0f} lượt sản phẩm")
    if LICH_SU is not None:
        thuc_cung_ky = ls[(ls["Year"] == NAM_CUOI) & (ls["Month"] == int(thang)) & (ls["Category"] == danh_muc)]["Item_Count"]
        if len(thuc_cung_ky):
            tt = float(thuc_cung_ky.iloc[0])
            st.caption(f"Thực tế cùng tháng {NAM_CUOI}: {tt:,.0f} (dự báo {NAM_DU_BAO} thay đổi {(gia_tri / tt - 1) * 100:+.1f}%).")

    mu_full = float(goi["scaler_full"].mean_[0])
    sigma_full = float(goi["scaler_full"].scale_[0])
    st.markdown(
        "**Bước 1. Tính biến thời gian.** "
        f"`Time_Idx = ({NAM_DU_BAO} − {goi['time_origin_year']}) × 12 + {thang} − 1 = {time_idx}`, "
        f"rồi chuẩn hóa Z-score với `μ = {mu_full:.4f}`, `σ = {sigma_full:.4f}` của dữ liệu huấn luyện đầy đủ: "
        f"`z = ({time_idx} − {mu_full:.4f}) / {sigma_full:.4f} = {z:.4f}`."
    )
    st.markdown("**Bước 2. Bật các biến tương ứng** (tháng 1 và Furniture là nhóm gốc nên không bật biến nào), "
                "rồi cộng `β × x` của các biến đang bật:")
    st.dataframe(bang_phan_ra.round(4), hide_index=True)
    st.markdown(f"**Bước 3. Cộng lại** ra `ln(ŷ) = {ln_du_bao:.4f}`, "
                f"**đổi về số lượng thật** `ŷ = exp({ln_du_bao:.4f}) = {gia_tri:,.2f}`.")
    st.caption("Cũng có thể đọc theo cách nhân: ŷ bằng tích các số ở cột `exp(β × x)`. Mức nền nhân với tác động của "
               "xu hướng, của tháng và của danh mục.")

# ------------------------------------------------------------ Tab 3: Độ chính xác
with tab_chinh_xac:
    st.subheader("Kết quả kiểm định (Train → Test theo thời gian)")
    ev = goi["eval_table"].copy()
    st.dataframe(ev, hide_index=True)
    try:
        dong = ev.iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R² (Test)", f"{float(dong['Test R2']):.4f}")
        m2.metric("MAE (Test)", f"{float(dong['Test MAE']):.2f}")
        m3.metric("RMSE (Test)", f"{float(dong['Test RMSE']):.2f}")
        m4.metric("MAPE (Test)", f"{float(dong['Test MAPE (%)']):.2f}%")
        st.caption(f"Số liệu của vòng cuối: {dong.iloc[0]}.")
    except (KeyError, ValueError, IndexError):
        st.info("Bảng kiểm định không có đủ cột R², MAE, RMSE, MAPE để hiển thị.")
    st.markdown(
        "- **MAPE** là sai số trung bình tính theo phần trăm; **MAE** là sai số tuyệt đối trung bình (cùng đơn vị với nhu cầu).\n"
        "- **R²** gần 1 nghĩa là mô hình giải thích được phần lớn biến động. R² cao một mình chưa đủ, vì mùa vụ đã giải thích sẵn nhiều.\n"
        "- Mô hình đầy đủ dùng để dự báo **không có tập Test riêng**, nên bảng trên chỉ là độ chính xác tham khảo.\n"
        "- Ở năm kiểm định, mô hình có xu hướng dự báo **thấp hơn thực tế** ở phần lớn các dòng."
    )

# ------------------------------------------------------------ Tab 4: Mô hình
with tab_mo_hinh:
    st.subheader("Hệ số của mô hình đầy đủ")
    ct = goi["coef_table_full"].copy()
    ct["Hệ số nhân exp(β)"] = np.exp(ct["Hệ số beta"]).round(3)
    st.dataframe(ct, hide_index=True)

    sigma_full = float(goi["scaler_full"].scale_[0])
    st.caption(
        f"Lưu ý: `Time_Idx` đã chuẩn hóa Z-score (`σ = {sigma_full:.4f}` tháng), nên `exp(β)` của `Time_Idx` "
        "là hệ số nhân cho mỗi 1 độ lệch chuẩn; tốc độ tăng trung bình từng tháng đã quy đổi được hiển thị ngay bên dưới."
    )

    i_t = COT.index("Time_Idx")
    tang_thang = float(np.exp(goi["model_full"].coef_[i_t] / goi["scaler_full"].scale_[0]) - 1)
    st.metric("Xu hướng ước lượng", f"{tang_thang * 100:+.2f}% mỗi tháng",
              delta=f"≈ {((1 + tang_thang) ** 12 - 1) * 100:.1f}% mỗi năm", delta_color="off")

    he_so = dict(zip(ct["Biến"], ct["Hệ số beta"]))
    mua_vu = pd.Series({m: float(np.exp(he_so.get(f"Month_{m}", 0.0))) for m in range(1, 13)}, name="Hệ số mùa vụ")
    mua_vu.index.name = "Tháng"
    st.markdown("**Mùa vụ:** nhu cầu mỗi tháng gấp bao nhiêu lần tháng 1 (cùng danh mục, cùng thời điểm).")
    st.bar_chart(mua_vu)

    dm_he_so = pd.Series({dm: float(np.exp(he_so.get(f"Category_{dm}", 0.0))) for dm in DANH_MUC}, name="Gấp bao nhiêu lần nhóm gốc")
    st.markdown("**Danh mục:** nhu cầu mỗi danh mục gấp bao nhiêu lần nhóm gốc (Furniture).")
    st.dataframe(dm_he_so.round(3))

    with st.expander("Ý nghĩa các khóa trong gói mô hình"):
        for khoa, mo_ta in goi.get("mo_ta_khoa", {}).items():
            st.markdown(f"- **{khoa}**: {mo_ta}")
