# -*- coding: utf-8 -*-
"""
Ứng dụng Streamlit: dự báo nhu cầu bán hàng theo tháng và danh mục
bằng hồi quy tuyến tính đa biến (mô hình log-linear).

Ứng dụng chỉ NẠP mô hình đã huấn luyện trong notebook (demand_model_bundle.joblib)
để trực quan hóa, giải thích và kiểm chứng, KHÔNG huấn luyện lại trên web.

Chạy:  streamlit run app.py
"""
import os
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title="Dự báo nhu cầu bán hàng", page_icon="📈", layout="wide")


# ============================================================ Cấu hình & tìm mô hình
def lay_danh_sach_duong_dan_model() -> list[Path]:
    """Liệt kê các vị trí tìm tệp .joblib theo thứ tự ưu tiên."""
    if os.environ.get("MODEL_PATH"):
        return [Path(os.environ["MODEL_PATH"])]
    thu_muc_app = Path(__file__).resolve().parent
    return [
        thu_muc_app / "demand_model_bundle.joblib",                    # cùng cấp trực tiếp với app.py (deploy repo phẳng)
        thu_muc_app / "models" / "demand_model_bundle.joblib",         # thư mục models/ cạnh app.py
        thu_muc_app.parent / "models" / "demand_model_bundle.joblib",  # cấu trúc CODE_DO_AN_1 (app/ cùng cấp models/)
    ]


def tim_duong_dan_model() -> tuple[Path | None, list[Path]]:
    cac_ung_vien = lay_danh_sach_duong_dan_model()
    for duong_dan in cac_ung_vien:
        if duong_dan.exists():
            return duong_dan, cac_ung_vien
    return None, cac_ung_vien


DUONG_DAN_MODEL, CAC_DUONG_DAN_DA_TIM = tim_duong_dan_model()

# Các khóa tối thiểu bắt buộc có trong gói mô hình (khớp BƯỚC 11 của notebook)
KHOA_BAT_BUOC = {
    "model_full", "scaler_full", "feature_columns", "train_years_full",
    "time_origin_year", "forecast_2019", "coef_table_full", "eval_table", "thong_tin_vong",
}

# Bảng màu thống nhất giữa tất cả biểu đồ (tương phản rõ cả nền sáng và nền tối)
BANG_MAU_DANH_MUC = {
    "Furniture": "#1f77b4",
    "Office Supplies": "#ff7f0e",
    "Technology": "#2ca02c",
}
HE_SO_Z_95 = 1.96


# ============================================================ Nạp mô hình
@st.cache_resource(show_spinner="Đang nạp mô hình...")
def nap_goi_mo_hinh(duong_dan: str, dau_thoi_gian: float):
    """Nạp gói mô hình một lần duy nhất; tự làm mới bộ nhớ đệm khi tệp thay đổi."""
    return joblib.load(duong_dan)


if DUONG_DAN_MODEL is None:
    ds_tim = "\n".join(f"- `{p}`" for p in CAC_DUONG_DAN_DA_TIM)
    st.error(
        "Không tìm thấy tệp mô hình `demand_model_bundle.joblib`.\n\n"
        f"Ứng dụng đã tìm tại các đường dẫn:\n{ds_tim}\n\n"
        "Hãy chạy notebook `Mo_phong_Confirm(v3)_DaSua.ipynb` (BƯỚC 11) để xuất tệp "
        "`demand_model_bundle.joblib`, rồi đặt tệp đó cùng cấp với `app.py` hoặc trong thư mục `models/`."
    )
    st.stop()

try:
    goi = nap_goi_mo_hinh(str(DUONG_DAN_MODEL), DUONG_DAN_MODEL.stat().st_mtime)
except Exception as loi:
    st.error(
        "Không đọc được tệp mô hình. Nguyên nhân thường gặp: phiên bản `scikit-learn`, `pandas`, `numpy` "
        "trên máy chạy app khác với lúc lưu mô hình. Hãy cài đúng phiên bản ghi trong `requirements.txt`."
    )
    st.exception(loi)
    st.stop()

thieu = KHOA_BAT_BUOC - set(goi.keys())
if thieu:
    st.error(f"Tệp mô hình thiếu các khóa bắt buộc: {sorted(thieu)}. Hãy chạy lại BƯỚC 11 của notebook.")
    st.stop()


# ============================================================ Dữ liệu dùng chung
NAM_DAU = int(min(goi["train_years_full"]))       # 2015
NAM_CUOI = int(max(goi["train_years_full"]))      # 2018
NAM_DU_BAO = NAM_CUOI + 1                         # 2019
COT = list(goi["feature_columns"])
DANH_MUC = sorted(goi["forecast_2019"]["Category"].unique())

LICH_SU = goi.get("lich_su")
TEST_PREDS = goi.get("test_predictions")
BASELINE_COMPARE = goi.get("baseline_compare")
SIGMA_LOG = float(goi["sigma_log"]) if goi.get("sigma_log") is not None else None

MAU_DANH_MUC_LIST = [BANG_MAU_DANH_MUC.get(dm, "#9467bd") for dm in DANH_MUC]

bang_du_bao = goi["forecast_2019"].copy()
pivot_lam_tron = bang_du_bao.pivot(index="Month", columns="Category", values="Du_bao_2019")
pivot_so_thuc = bang_du_bao.pivot(index="Month", columns="Category", values="Du_bao_2019_chua_lam_tron")
pivot_lam_tron.index.name = pivot_so_thuc.index.name = "Tháng"

tong_nam_cuoi = None
ls = None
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


def ve_bieu_do_lich_su_du_bao(danh_muc_chon: list[str], hien_khoang: bool) -> alt.Chart:
    """Vẽ biểu đồ chuỗi lịch sử 2015–2018 (nét liền) nối dự báo 2019 (nét đứt) không bị cắt chú thích."""
    nhan_thuc_te = f"Thực tế ({NAM_DAU}–{NAM_CUOI})"
    nhan_du_bao = f"Dự báo ({NAM_DU_BAO})"

    du_bao_df = bang_du_bao[bang_du_bao["Category"].isin(danh_muc_chon)].copy()
    du_bao_df["YearMonth"] = pd.to_datetime(
        pd.DataFrame({"year": NAM_DU_BAO, "month": du_bao_df["Month"], "day": 1})
    )
    du_bao_df = du_bao_df.rename(columns={"Category": "Danh mục", "Du_bao_2019_chua_lam_tron": "Lượt sản phẩm"})
    du_bao_df["Loại"] = nhan_du_bao
    if SIGMA_LOG is not None:
        du_bao_df["Khoảng thấp"] = du_bao_df["Lượt sản phẩm"] * np.exp(-HE_SO_Z_95 * SIGMA_LOG)
        du_bao_df["Khoảng cao"] = du_bao_df["Lượt sản phẩm"] * np.exp(HE_SO_Z_95 * SIGMA_LOG)

    mau_chon = [BANG_MAU_DANH_MUC.get(dm, "#9467bd") for dm in danh_muc_chon]
    color_enc = alt.Color(
        "Danh mục:N",
        scale=alt.Scale(domain=danh_muc_chon, range=mau_chon),
        legend=alt.Legend(orient="top", direction="horizontal", title=None, columns=3),
    )

    if ls is not None:
        thuc_te_df = ls[ls["Category"].isin(danh_muc_chon)].copy()
        thuc_te_df["YearMonth"] = pd.to_datetime(thuc_te_df["YearMonth"])
        thuc_te_df = thuc_te_df.rename(columns={"Category": "Danh mục", "Item_Count": "Lượt sản phẩm"})
        thuc_te_df["Loại"] = nhan_thuc_te

        # Mốc nối tháng 12 năm cuối chỉ dùng cho đường nét đứt để tránh đứt đoạn giữa 2018 và 2019
        moc_noi = thuc_te_df[thuc_te_df["YearMonth"] == thuc_te_df["YearMonth"].max()][
            ["YearMonth", "Danh mục", "Lượt sản phẩm"]
        ].copy()
        moc_noi["Loại"] = nhan_du_bao

        duong_df = pd.concat(
            [
                thuc_te_df[["YearMonth", "Danh mục", "Lượt sản phẩm", "Loại"]],
                moc_noi,
                du_bao_df[["YearMonth", "Danh mục", "Lượt sản phẩm", "Loại"]],
            ],
            ignore_index=True,
        )
        diem_df = pd.concat(
            [
                thuc_te_df[["YearMonth", "Danh mục", "Lượt sản phẩm", "Loại"]],
                du_bao_df[["YearMonth", "Danh mục", "Lượt sản phẩm", "Loại"]],
            ],
            ignore_index=True,
        )

        dash_enc = alt.StrokeDash(
            "Loại:N",
            scale=alt.Scale(domain=[nhan_thuc_te, nhan_du_bao], range=[[1, 0], [6, 4]]),
            legend=alt.Legend(orient="bottom", direction="horizontal", title=None, columns=2),
        )

        layers: list[alt.Chart] = []
        if hien_khoang and SIGMA_LOG is not None:
            band = (
                alt.Chart(du_bao_df)
                .mark_area(opacity=0.16)
                .encode(
                    x=alt.X("YearMonth:T", title="Thời gian"),
                    y=alt.Y("Khoảng thấp:Q", title="Số lượt sản phẩm / tháng"),
                    y2="Khoảng cao:Q",
                    color=color_enc,
                    tooltip=[
                        alt.Tooltip("YearMonth:T", title="Tháng", format="%m/%Y"),
                        alt.Tooltip("Danh mục:N"),
                        alt.Tooltip("Lượt sản phẩm:Q", title="Dự báo", format=",.1f"),
                        alt.Tooltip("Khoảng thấp:Q", title="Khoảng thấp (xấp xỉ)", format=",.0f"),
                        alt.Tooltip("Khoảng cao:Q", title="Khoảng cao (xấp xỉ)", format=",.0f"),
                    ],
                )
            )
            layers.append(band)

        lines = (
            alt.Chart(duong_df)
            .mark_line(strokeWidth=2.2)
            .encode(
                x=alt.X("YearMonth:T", title="Thời gian", axis=alt.Axis(format="%m/%Y")),
                y=alt.Y("Lượt sản phẩm:Q", title="Số lượt sản phẩm / tháng"),
                color=color_enc,
                strokeDash=dash_enc,
            )
        )
        points = (
            alt.Chart(diem_df)
            .mark_point(filled=True, size=36)
            .encode(
                x=alt.X("YearMonth:T"),
                y=alt.Y("Lượt sản phẩm:Q"),
                color=color_enc,
                tooltip=[
                    alt.Tooltip("YearMonth:T", title="Tháng", format="%m/%Y"),
                    alt.Tooltip("Danh mục:N"),
                    alt.Tooltip("Loại:N"),
                    alt.Tooltip("Lượt sản phẩm:Q", title="Lượt sản phẩm", format=",.1f"),
                ],
            )
        )
        moc_ngan = (
            alt.Chart(pd.DataFrame({"moc": [pd.Timestamp(f"{NAM_CUOI}-12-15")]}))
            .mark_rule(color="#888888", strokeDash=[4, 4], strokeWidth=1.2)
            .encode(x="moc:T")
        )
        layers.extend([lines, points, moc_ngan])
        return alt.layer(*layers).properties(height=380).interactive(bind_y=False)

    # Nhánh dự phòng khi gói mô hình cũ không có khóa lich_su
    layers = []
    if hien_khoang and SIGMA_LOG is not None:
        layers.append(
            alt.Chart(du_bao_df)
            .mark_area(opacity=0.16)
            .encode(
                x=alt.X("Month:O", title="Tháng", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Khoảng thấp:Q", title="Số lượt sản phẩm / tháng"),
                y2="Khoảng cao:Q",
                color=color_enc,
            )
        )
    layers.append(
        alt.Chart(du_bao_df)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("Month:O", title="Tháng", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Lượt sản phẩm:Q", title="Số lượt sản phẩm / tháng"),
            color=color_enc,
            tooltip=[
                alt.Tooltip("Month:O", title="Tháng"),
                alt.Tooltip("Danh mục:N"),
                alt.Tooltip("Lượt sản phẩm:Q", title="Dự báo", format=",.1f"),
            ],
        )
    )
    return alt.layer(*layers).properties(height=360)


# ============================================================ Thanh bên
with st.sidebar:
    st.header("Về ứng dụng")
    st.write(
        "Dự báo số lượt sản phẩm bán ra mỗi tháng theo danh mục bằng **hồi quy tuyến tính đa biến** "
        "trên thang log: `ln(y) = β0 + β1·Thời gian + β·Tháng + β·Danh mục`."
    )
    st.caption(
        f"Mô hình đầy đủ học từ dữ liệu {NAM_DAU}–{NAM_CUOI}. "
        f"Mô hình kiểm định: {goi['thong_tin_vong']}."
    )

    luc_luu = goi.get("phien_ban_thu_vien", {})
    hien_tai_ml = {
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    khac = {k: (luc_luu[k], v) for k, v in hien_tai_ml.items() if luc_luu.get(k) and luc_luu[k] != v}
    if khac:
        st.warning(
            "Phiên bản thư viện khác lúc lưu mô hình: "
            + "; ".join(f"{k} (lúc lưu {a}, đang chạy {b})" for k, (a, b) in khac.items())
        )

    hien_tai_hien_thi = {
        "python": sys.version.split()[0],
        **hien_tai_ml,
        "streamlit": st.__version__,
        "altair": alt.__version__,
    }
    with st.expander("Phiên bản thư viện & Nguồn mô hình"):
        st.caption(f"Tệp nạp: `{DUONG_DAN_MODEL.name}` (`{DUONG_DAN_MODEL.parent.name}/`)")
        cac_thu_vien = ["python", "scikit-learn", "pandas", "numpy", "joblib", "streamlit", "altair"]
        bang_md = ["| Thư viện | Lưu | Chạy |", "|---|---|---|"]
        for tv in cac_thu_vien:
            bang_md.append(f"| `{tv}` | {luc_luu.get(tv, '—')} | {hien_tai_hien_thi.get(tv, '—')} |")
        st.markdown("\n".join(bang_md))


# ============================================================ Nội dung chính
st.title("📈 Dự báo nhu cầu bán hàng")
st.warning(
    f"**Lưu ý:** dự báo {NAM_DU_BAO} là **ngoại suy** và chưa có số thực để kiểm tra. "
    "Độ chính xác chỉ tham khảo từ kết quả kiểm định ở tab *Độ chính xác*. "
    "`Item_Count` là số dòng sản phẩm trong đơn hàng, không phải số lượng đơn vị hàng."
)

tab_mo_hinh, tab_giai_thich, tab_chinh_xac, tab_du_bao = st.tabs(
    ["Mô hình", "Giải thích một dự báo", "Độ chính xác", f"Dự báo {NAM_DU_BAO}"]
)


# ------------------------------------------------------------ Tab 1: Mô hình
with tab_mo_hinh:
    st.subheader("Hệ số của mô hình đầy đủ")
    ct = goi["coef_table_full"].copy()
    ct["Hệ số nhân exp(β)"] = np.exp(ct["Hệ số beta"])
    st.dataframe(
        ct,
        width="stretch",
        hide_index=True,
        height=(len(ct) + 1) * 35 + 3,
        column_config={
            "Hệ số beta": st.column_config.NumberColumn(format="%.4f"),
            "Hệ số nhân exp(β)": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    sigma_full = float(goi["scaler_full"].scale_[0])
    st.caption(
        f"Lưu ý: `Time_Idx` đã chuẩn hóa Z-score (`σ = {sigma_full:.4f}` tháng), nên `exp(β)` của `Time_Idx` "
        "là hệ số nhân cho mỗi 1 độ lệch chuẩn; tốc độ tăng trung bình từng tháng đã quy đổi được hiển thị ngay bên dưới."
    )

    i_t = COT.index("Time_Idx")
    tang_thang = float(np.exp(goi["model_full"].coef_[i_t] / goi["scaler_full"].scale_[0]) - 1)
    st.metric(
        "Xu hướng ước lượng",
        f"{tang_thang * 100:+.2f}% mỗi tháng",
        delta=f"≈ {((1 + tang_thang) ** 12 - 1) * 100:.1f}% mỗi năm",
        delta_color="off",
    )

    he_so = dict(zip(ct["Biến"], ct["Hệ số beta"]))
    mua_vu_df = pd.DataFrame({
        "Tháng": list(range(1, 13)),
        "Hệ số mùa vụ": [float(np.exp(he_so.get(f"Month_{m}", 0.0))) for m in range(1, 13)],
    })
    st.markdown("**Mùa vụ:** nhu cầu mỗi tháng gấp bao nhiêu lần tháng 1 (cùng danh mục, cùng thời điểm).")
    cot_mua_vu = (
        alt.Chart(mua_vu_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color="#5ca8e6")
        .encode(
            x=alt.X("Tháng:O", title="Tháng", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Hệ số mùa vụ:Q", title="Gấp bao nhiêu lần tháng 1"),
            tooltip=[
                alt.Tooltip("Tháng:O", title="Tháng"),
                alt.Tooltip("Hệ số mùa vụ:Q", title="Gấp tháng 1", format=".3f"),
            ],
        )
    )
    moc_1 = (
        alt.Chart(pd.DataFrame({"y": [1.0]}))
        .mark_rule(color="#d62728", strokeDash=[4, 4], strokeWidth=1.4)
        .encode(y="y:Q")
    )
    st.altair_chart(alt.layer(cot_mua_vu, moc_1).properties(height=300), width="stretch", theme="streamlit")

    dm_df = pd.DataFrame({
        "Danh mục": DANH_MUC,
        "Gấp bao nhiêu lần nhóm gốc (Furniture)": [float(np.exp(he_so.get(f"Category_{dm}", 0.0))) for dm in DANH_MUC],
    })
    st.markdown("**Danh mục:** nhu cầu mỗi danh mục gấp bao nhiêu lần nhóm gốc (Furniture).")
    st.dataframe(
        dm_df,
        width="stretch",
        hide_index=True,
        height=(len(dm_df) + 1) * 35 + 3,
        column_config={
            "Gấp bao nhiêu lần nhóm gốc (Furniture)": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    with st.expander("Ý nghĩa các khóa trong gói mô hình"):
        for khoa, mo_ta in goi.get("mo_ta_khoa", {}).items():
            st.markdown(f"- **{khoa}**: {mo_ta}")


# ------------------------------------------------------------ Tab 2: Giải thích một dự báo
with tab_giai_thich:
    st.subheader("Mô hình tính ra một dự báo như thế nào?")
    c1, c2 = st.columns(2)
    thang = c1.selectbox("Tháng", list(range(1, 13)), index=10, format_func=lambda m: f"Tháng {m}", key="thang")
    danh_muc = c2.selectbox("Danh mục", DANH_MUC, index=min(1, len(DANH_MUC) - 1), key="danh_muc")

    gia_tri, ln_du_bao, time_idx, z, bang_phan_ra = du_bao_mot_thang(int(thang), danh_muc)

    delta_cung_ky = None
    ghi_chu_cung_ky = None
    if ls is not None:
        thuc_cung_ky = ls[(ls["Year"] == NAM_CUOI) & (ls["Month"] == int(thang)) & (ls["Category"] == danh_muc)]["Item_Count"]
        if len(thuc_cung_ky):
            tt = float(thuc_cung_ky.iloc[0])
            delta_cung_ky = f"{(gia_tri / tt - 1) * 100:+.1f}% so với cùng kỳ {NAM_CUOI}"
            ghi_chu_cung_ky = f"Thực tế cùng tháng {NAM_CUOI}: **{tt:,.0f}** lượt sản phẩm."

    if SIGMA_LOG is not None:
        thap = gia_tri * np.exp(-HE_SO_Z_95 * SIGMA_LOG)
        cao = gia_tri * np.exp(HE_SO_Z_95 * SIGMA_LOG)
        k1, k2 = st.columns(2)
        k1.metric(f"Dự báo {danh_muc}, tháng {thang}/{NAM_DU_BAO}", f"{gia_tri:,.0f} lượt sản phẩm", delta=delta_cung_ky)
        k2.metric(
            "Khoảng dao động tham khảo (±1.96σ)",
            f"{thap:,.0f} – {cao:,.0f}",
            delta=f"σ = {SIGMA_LOG:.4f} (thang log, mang tính tham khảo)",
            delta_color="off",
        )
    else:
        st.metric(f"Dự báo {danh_muc}, tháng {thang}/{NAM_DU_BAO}", f"{gia_tri:,.0f} lượt sản phẩm", delta=delta_cung_ky)

    if ghi_chu_cung_ky:
        st.caption(ghi_chu_cung_ky)

    mu_full = float(goi["scaler_full"].mean_[0])
    sigma_full = float(goi["scaler_full"].scale_[0])
    st.markdown(
        "**Bước 1. Tính biến thời gian.** "
        f"`Time_Idx = ({NAM_DU_BAO} − {goi['time_origin_year']}) × 12 + {thang} − 1 = {time_idx}`, "
        f"rồi chuẩn hóa Z-score với `μ = {mu_full:.4f}`, `σ = {sigma_full:.4f}` của dữ liệu huấn luyện đầy đủ: "
        f"`z = ({time_idx} − {mu_full:.4f}) / {sigma_full:.4f} = {z:.4f}`."
    )
    st.markdown(
        "**Bước 2. Bật các biến tương ứng** (tháng 1 và Furniture là nhóm gốc nên không bật biến nào), "
        "rồi cộng `β × x` của các biến đang bật:"
    )
    st.dataframe(
        bang_phan_ra,
        width="stretch",
        hide_index=True,
        height=(len(bang_phan_ra) + 1) * 35 + 3,
        column_config={
            "x": st.column_config.NumberColumn(format="%.4f"),
            "β": st.column_config.NumberColumn(format="%.4f"),
            "β × x": st.column_config.NumberColumn(format="%.4f"),
            "exp(β × x)": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.markdown(
        f"**Bước 3. Cộng lại** ra `ln(ŷ) = {ln_du_bao:.4f}`, "
        f"**đổi về số lượng thật** `ŷ = exp({ln_du_bao:.4f}) = {gia_tri:,.2f}`."
    )
    st.caption(
        "Cũng có thể đọc theo cách nhân: ŷ bằng tích các số ở cột `exp(β × x)`. Mức nền nhân với tác động của "
        "xu hướng, của tháng và của danh mục."
    )


# ------------------------------------------------------------ Tab 3: Độ chính xác
with tab_chinh_xac:
    st.subheader("Kết quả kiểm định (Train → Test theo thời gian)")
    ev = goi["eval_table"].copy()
    ev_hien_thi = ev.rename(
        columns={
            "Train R2": "Train R²",
            "Test R2": "Test R²",
            "Lệch R2": "Lệch R²",
            "Test MAE": "MAE",
            "Test RMSE": "RMSE",
            "Test MAPE (%)": "MAPE (%)",
        }
    )
    st.dataframe(
        ev_hien_thi,
        width="stretch",
        hide_index=True,
        height=(len(ev_hien_thi) + 1) * 35 + 3,
        column_config={
            "Vòng kiểm định": st.column_config.TextColumn(width="medium"),
            "Train/Test": st.column_config.TextColumn(width="small"),
            "Max VIF": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Train R²": st.column_config.NumberColumn(format="%.4f", width="small"),
            "Test R²": st.column_config.NumberColumn(format="%.4f", width="small"),
            "Lệch R²": st.column_config.NumberColumn(format="%.4f", width="small"),
            "MAE": st.column_config.NumberColumn(format="%.2f", width="small"),
            "RMSE": st.column_config.NumberColumn(format="%.2f", width="small"),
            "MAPE (%)": st.column_config.NumberColumn(format="%.2f", width="small"),
        },
    )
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

    # --- So sánh với Baseline (BƯỚC 9.4) ---
    if BASELINE_COMPARE is not None and len(BASELINE_COMPARE) >= 2:
        st.subheader("So sánh với cách dự báo đơn giản (Baseline — cùng kỳ năm trước)")
        bl = BASELINE_COMPARE.copy().rename(columns={"R2": "R²"})
        st.dataframe(
            bl,
            width="stretch",
            hide_index=True,
            height=(len(bl) + 1) * 35 + 3,
            column_config={
                "MAE": st.column_config.NumberColumn(format="%.2f"),
                "RMSE": st.column_config.NumberColumn(format="%.2f"),
                "MAPE (%)": st.column_config.NumberColumn(format="%.2f"),
                "R²": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        try:
            hq, dg = bl.iloc[0], bl.iloc[1]
            giam_mape = float(dg["MAPE (%)"]) - float(hq["MAPE (%)"])
            giam_mae = float(dg["MAE"]) - float(hq["MAE"])
            tang_r2 = float(hq["R²"]) - float(dg["R²"])
            st.success(
                f"So với cách lấy cùng kỳ năm trước, **Hồi quy tuyến tính** giảm MAPE từ "
                f"**{float(dg['MAPE (%)']):.2f}%** xuống **{float(hq['MAPE (%)']):.2f}%** (giảm **{giam_mape:.2f}** điểm %), "
                f"giảm MAE **{giam_mae:.2f}** lượt/tháng và tăng R² thêm **+{tang_r2:.4f}**."
            )
        except (KeyError, ValueError, IndexError):
            pass

    # --- Biểu đồ kiểm chứng Thực tế vs Dự báo & Phần dư (BƯỚC 9.3) ---
    nhan_xet_lech = "Ở năm kiểm định, mô hình có xu hướng dự báo **thấp hơn thực tế** ở phần lớn các dòng."
    if TEST_PREDS is not None and len(TEST_PREDS) > 0:
        tp = TEST_PREDS.copy()
        cot_du_bao_plot = "Du_bao_chua_lam_tron" if "Du_bao_chua_lam_tron" in tp.columns else "Dự báo"
        st.subheader(f"Biểu đồ kiểm chứng trên tập Test ({goi['thong_tin_vong']})")

        color_tp = alt.Color(
            "Danh mục:N",
            scale=alt.Scale(domain=DANH_MUC, range=MAU_DANH_MUC_LIST),
            legend=alt.Legend(orient="bottom", direction="horizontal", title=None, columns=3),
        )

        col_trai, col_phai = st.columns(2)
        with col_trai:
            max_val = float(max(tp["Thực tế"].max(), tp[cot_du_bao_plot].max())) * 1.05
            duong_45 = (
                alt.Chart(pd.DataFrame({"x": [0.0, max_val], "y": [0.0, max_val]}))
                .mark_line(color="#d62728", strokeDash=[5, 4], strokeWidth=1.6)
                .encode(x="x:Q", y="y:Q")
            )
            diem_tt_db = (
                alt.Chart(tp)
                .mark_circle(size=70, opacity=0.85)
                .encode(
                    x=alt.X("Thực tế:Q", title="Thực tế (Item_Count)", scale=alt.Scale(domain=[0, max_val])),
                    y=alt.Y(f"{cot_du_bao_plot}:Q", title="Dự báo (Item_Count)", scale=alt.Scale(domain=[0, max_val])),
                    color=color_tp,
                    tooltip=[
                        alt.Tooltip("Tháng:N"),
                        alt.Tooltip("Danh mục:N"),
                        alt.Tooltip("Thực tế:Q", format=",.0f"),
                        alt.Tooltip(f"{cot_du_bao_plot}:Q", title="Dự báo", format=",.1f"),
                        alt.Tooltip("Sai số (%):Q", format=".1f"),
                    ],
                )
            )
            bieu_do_tt_db = alt.layer(duong_45, diem_tt_db).properties(
                title="Thực tế vs Dự báo (đường đỏ: dự báo hoàn hảo y = x)",
                height=340,
            )
            st.altair_chart(bieu_do_tt_db, width="stretch", theme="streamlit")

        with col_phai:
            if {"ln_Du_bao", "Phan_du_log"}.issubset(tp.columns):
                duong_0 = (
                    alt.Chart(pd.DataFrame({"y": [0.0]}))
                    .mark_rule(color="#d62728", strokeDash=[5, 4], strokeWidth=1.6)
                    .encode(y="y:Q")
                )
                diem_pd = (
                    alt.Chart(tp)
                    .mark_circle(size=70, opacity=0.85)
                    .encode(
                        x=alt.X("ln_Du_bao:Q", title="Giá trị dự báo ln(Item_Count)", scale=alt.Scale(zero=False)),
                        y=alt.Y("Phan_du_log:Q", title="Phần dư thang log: ln(y) − ln(ŷ)"),
                        color=color_tp,
                        tooltip=[
                            alt.Tooltip("Tháng:N"),
                            alt.Tooltip("Danh mục:N"),
                            alt.Tooltip("Thực tế:Q", format=",.0f"),
                            alt.Tooltip(f"{cot_du_bao_plot}:Q", title="Dự báo", format=",.1f"),
                            alt.Tooltip("Phan_du_log:Q", title="Phần dư log", format="+.4f"),
                        ],
                    )
                )
                bieu_do_pd = alt.layer(duong_0, diem_pd).properties(
                    title="Biểu đồ phần dư thang Log (quanh đường 0 là tốt)",
                    height=340,
                )
                st.altair_chart(bieu_do_pd, width="stretch", theme="streamlit")

        so_thap_hon = int((tp["Thực tế"] > tp[cot_du_bao_plot]).sum())
        tong_dong = len(tp)
        if "Phan_du_log" in tp.columns:
            tb_pd = float(tp["Phan_du_log"].mean())
            nhan_xet_lech = (
                f"Ở năm kiểm định, mô hình dự báo **thấp hơn thực tế ở {so_thap_hon}/{tong_dong} dòng** "
                f"(phần dư trung bình thang log = `{tb_pd:+.4f}`"
                + (f", độ lệch chuẩn `σ = {SIGMA_LOG:.4f}`)." if SIGMA_LOG is not None else ").")
            )
        else:
            nhan_xet_lech = f"Ở năm kiểm định, mô hình dự báo **thấp hơn thực tế ở {so_thap_hon}/{tong_dong} dòng**."

        with st.expander(f"Xem bảng đối chiếu chi tiết {tong_dong} điểm trên tập Test"):
            cot_bang_test = [
                c for c in ["Tháng", "Danh mục", "Thực tế", "Dự báo", "Sai số (Thực tế - Dự báo)", "Sai số (%)"]
                if c in tp.columns
            ]
            st.dataframe(
                tp[cot_bang_test],
                width="stretch",
                hide_index=True,
                column_config={
                    "Thực tế": st.column_config.NumberColumn(format="%d"),
                    "Dự báo": st.column_config.NumberColumn(format="%.1f"),
                    "Sai số (Thực tế - Dự báo)": st.column_config.NumberColumn(format="%+.1f"),
                    "Sai số (%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )

    st.markdown(
        "- **MAPE** là sai số trung bình tính theo phần trăm; **MAE** là sai số tuyệt đối trung bình (cùng đơn vị với nhu cầu).\n"
        "- **R²** gần 1 nghĩa là mô hình giải thích được phần lớn biến động. R² cao một mình chưa đủ, vì mùa vụ đã giải thích sẵn nhiều.\n"
        "- Mô hình đầy đủ dùng để dự báo **không có tập Test riêng**, nên kết quả kiểm định ở trên chỉ mang tính tham khảo.\n"
        f"- {nhan_xet_lech}"
    )


# ------------------------------------------------------------ Tab 4: Dự báo cả năm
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

    if ls is not None:
        st.subheader(f"Lịch sử {NAM_DAU}–{NAM_CUOI} và dự báo {NAM_DU_BAO}")
    else:
        st.subheader(f"Đường dự báo {NAM_DU_BAO} theo danh mục")

    c_loc, c_khoang = st.columns([3, 2])
    danh_muc_chon = c_loc.multiselect(
        "Danh mục hiển thị trên biểu đồ",
        options=DANH_MUC,
        default=DANH_MUC,
        key="loc_danh_muc",
    )
    hien_khoang = False
    if SIGMA_LOG is not None:
        c_khoang.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        hien_khoang = c_khoang.checkbox(
            f"Hiện khoảng tham khảo xấp xỉ (±1.96σ, σ = {SIGMA_LOG:.4f})",
            value=False,
            key="hien_khoang_du_bao",
        )

    if danh_muc_chon:
        st.altair_chart(ve_bieu_do_lich_su_du_bao(danh_muc_chon, hien_khoang), width="stretch", theme="streamlit")
        if hien_khoang and SIGMA_LOG is not None:
            st.caption(
                f"Vùng mờ là khoảng dao động tham khảo xấp xỉ `ŷ · exp(±1.96 · σ)` tính từ độ lệch chuẩn phần dư "
                f"thang log tập Test (`σ = {SIGMA_LOG:.4f}`), **không phải khoảng dự báo thống kê chính thức**."
            )
    else:
        st.info("Hãy chọn ít nhất 1 danh mục để hiển thị biểu đồ.")

    st.subheader("Bảng dự báo theo tháng")
    bang_hien_thi = pivot_lam_tron.copy()
    bang_hien_thi["Tổng tháng"] = bang_hien_thi.sum(axis=1)
    st.dataframe(
        bang_hien_thi,
        width="stretch",
        height=(len(bang_hien_thi) + 1) * 35 + 3,
        column_config={c: st.column_config.NumberColumn(format="%d") for c in bang_hien_thi.columns},
    )
    st.caption(
        f"Số liệu từng tháng đã làm tròn về số nguyên để dễ đọc; tổng cả năm ở thẻ chỉ số phía trên "
        f"({tong_tat_ca:,.1f} → {tong_tat_ca:,.0f}) cộng từ giá trị thực chưa làm tròn để tránh sai số tích lũy."
    )

    if SIGMA_LOG is not None:
        with st.expander(f"Xem bảng dự báo {NAM_DU_BAO} kèm khoảng tham khảo xấp xỉ (±1.96σ)"):
            bang_khoang = bang_du_bao[["Month", "Category", "Du_bao_2019_chua_lam_tron"]].copy()
            bang_khoang["Thấp (xấp xỉ)"] = bang_khoang["Du_bao_2019_chua_lam_tron"] * np.exp(-HE_SO_Z_95 * SIGMA_LOG)
            bang_khoang["Cao (xấp xỉ)"] = bang_khoang["Du_bao_2019_chua_lam_tron"] * np.exp(HE_SO_Z_95 * SIGMA_LOG)
            bang_khoang = bang_khoang.rename(
                columns={"Month": "Tháng", "Category": "Danh mục", "Du_bao_2019_chua_lam_tron": "Dự báo"}
            )
            st.dataframe(
                bang_khoang,
                width="stretch",
                hide_index=True,
                column_config={
                    "Tháng": st.column_config.NumberColumn(format="%d"),
                    "Dự báo": st.column_config.NumberColumn(format="%.1f"),
                    "Thấp (xấp xỉ)": st.column_config.NumberColumn(format="%.0f"),
                    "Cao (xấp xỉ)": st.column_config.NumberColumn(format="%.0f"),
                },
            )

    bang_xuat = bang_du_bao.drop(columns="Time_Idx", errors="ignore").rename(
        columns={
            "Month": "Tháng",
            "Category": "Danh mục",
            "Du_bao_2019": "Dự báo (làm tròn)",
            "Du_bao_2019_chua_lam_tron": "Dự báo (số thực)",
        }
    )
    if SIGMA_LOG is not None:
        bang_xuat["Khoảng thấp (xấp xỉ)"] = (bang_xuat["Dự báo (số thực)"] * np.exp(-HE_SO_Z_95 * SIGMA_LOG)).round(1)
        bang_xuat["Khoảng cao (xấp xỉ)"] = (bang_xuat["Dự báo (số thực)"] * np.exp(HE_SO_Z_95 * SIGMA_LOG)).round(1)
    csv = bang_xuat.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Tải bảng dự báo (CSV)", data=csv, file_name=f"du_bao_{NAM_DU_BAO}.csv", mime="text/csv")
