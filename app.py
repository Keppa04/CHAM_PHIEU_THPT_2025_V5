import csv
import io
import json
import os
import tempfile
from PIL import Image
import streamlit as st

from ma_nguon.xu_ly_anh import ChamPhieuTHPT2025
from kiem_thu_hang_loat import danh_gia_ground_truth_tu_du_lieu

st.set_page_config(page_title="Chấm Phiếu Trắc Nghiệm THPT 2025", layout="wide")

st.title("Hệ thống Nhận diện và Chấm phiếu Trắc nghiệm THPT 2025")
st.caption("Đồ án môn học Xử lý ảnh | Nhóm thực hiện: 2 sinh viên")

with st.sidebar:
    st.header("Cấu hình thuật toán")
    che_do = st.selectbox(
        "Phương pháp tiền xử lý ảnh",
        ["clahe_gaussian", "gaussian", "goc"],
        format_func=lambda x: {
            "clahe_gaussian": "Cân bằng sáng CLAHE + Lọc Gaussian",
            "gaussian": "Lọc nhiễu Gaussian",
            "goc": "Ảnh mức xám gốc",
        }[x],
    )
    fill_thresh = st.slider(
        "Ngưỡng nhận diện ô tô đen",
        min_value=0.12,
        max_value=0.65,
        value=0.22,
        step=0.02,
        help="Mặc định 0.22 đã hiệu chỉnh trên phiếu thật. Giảm xuống (0.16 - 0.20) nếu bút chì rất nhạt; tăng lên (0.30 trở lên) nếu phiếu có nhiều vết bẩn.",
    )
    double_ratio = st.slider(
        "Độ nhạy phát hiện tô nhiều ô",
        min_value=0.55,
        max_value=0.95,
        value=0.78,
        step=0.05,
    )

tab_cham, tab_buoc, tab_hang_loat = st.tabs([
    "Chấm phiếu trực tiếp",
    "Minh họa các bước xử lý ảnh",
    "Kiểm thử thư mục tập Test",
])

OPT_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}
TF_MAP = {0: "Đúng", 1: "Sai"}


def _chuan_hoa_map_list(raw_map):
    out = {}
    if not isinstance(raw_map, dict):
        return out
    for k, v in raw_map.items():
        key_str = str(k)
        out[key_str] = list(v) if isinstance(v, (list, tuple, set)) else []
    return out


def _chuan_hoa_map_str(raw_map):
    out = {}
    if not isinstance(raw_map, dict):
        return out
    for k, v in raw_map.items():
        out[str(k)] = "" if v is None else str(v)
    return out


def _sap_xep_keys_so(mapping):
    def _sort_key(k):
        try:
            return (0, int(k))
        except (ValueError, TypeError):
            return (1, str(k))

    return sorted(mapping.keys(), key=_sort_key)


def _chuan_hoa_record(record, fallback_name=""):
    rec = dict(record) if isinstance(record, dict) else {}
    res_raw = rec.get("res") if isinstance(rec.get("res"), dict) else {}
    stats_raw = rec.get("stats") if isinstance(rec.get("stats"), dict) else {}
    err_raw = rec.get("err")
    warn_raw = rec.get("warn")

    if isinstance(err_raw, list):
        err_list = [str(x) for x in err_raw]
    elif err_raw:
        err_list = [str(err_raw)]
    else:
        err_list = []

    if isinstance(warn_raw, list):
        warn_str = "; ".join(str(x) for x in warn_raw if x)
    else:
        warn_str = "" if warn_raw is None else str(warn_raw)

    rec["org"] = str(rec.get("org") or fallback_name or "")
    rec["sbd"] = str(rec.get("sbd") if rec.get("sbd") is not None else "")
    rec["mdt"] = str(rec.get("mdt") if rec.get("mdt") is not None else "")
    rec["err"] = err_list
    rec["warn"] = warn_str
    rec["stats"] = stats_raw
    rec["out"] = str(rec.get("out") or "")
    rec["res"] = {
        "fc": _chuan_hoa_map_list(res_raw.get("fc")),
        "tf": _chuan_hoa_map_list(res_raw.get("tf")),
        "dg": _chuan_hoa_map_str(res_raw.get("dg")),
    }
    return rec


def dem_trang_thai_phan(res_dict):
    norm = _chuan_hoa_map_list(res_dict)
    hop_le = sum(1 for v in norm.values() if len(v) == 1)
    nhieu_o = sum(1 for v in norm.values() if len(v) > 1)
    bo_trong = sum(1 for v in norm.values() if len(v) == 0)
    return hop_le, nhieu_o, bo_trong


def lay_danh_sach_cot_csv():
    cols = [
        "Ten_File",
        "SBD",
        "Ma_De",
        "P1_HopLe",
        "P1_ToNhieu",
        "P1_BoTrong",
        "P2_HopLe",
        "P2_ToNhieu",
        "P2_BoTrong",
        "Khong_Chac_Chan",
        "So_Loi",
        "Canh_Bao",
    ]
    for q in range(1, 41):
        cols.append(f"P1_C{q}")
    for q in range(1, 9):
        for sub in ("a", "b", "c", "d"):
            cols.append(f"P2_C{q}{sub}")
    for q in range(1, 7):
        cols.append(f"P3_C{q}")
    return cols


def tao_csv_tu_ket_qua(results_list):
    fieldnames = lay_danh_sach_cot_csv()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    for raw_r in results_list:
        r = _chuan_hoa_record(raw_r)
        fc_map = r["res"]["fc"]
        tf_map = r["res"]["tf"]
        dg_map = r["res"]["dg"]

        p1_ok, p1_multi, p1_empty = dem_trang_thai_phan(fc_map)
        p2_ok, p2_multi, p2_empty = dem_trang_thai_phan(tf_map)

        row = {col: "" for col in fieldnames}
        row.update({
            "Ten_File": os.path.basename(r["org"]),
            "SBD": r["sbd"],
            "Ma_De": r["mdt"],
            "P1_HopLe": p1_ok,
            "P1_ToNhieu": p1_multi,
            "P1_BoTrong": p1_empty,
            "P2_HopLe": p2_ok,
            "P2_ToNhieu": p2_multi,
            "P2_BoTrong": p2_empty,
            "Khong_Chac_Chan": r.get("stats", {}).get("uncertain_items", 0),
            "So_Loi": len(r["err"]),
            "Canh_Bao": r["warn"],
        })

        for q in range(1, 41):
            ans = fc_map.get(str(q), [])
            row[f"P1_C{q}"] = "".join(OPT_MAP[i] for i in ans if i in OPT_MAP)

        for idx in range(32):
            q_num = idx // 4 + 1
            sub = ("a", "b", "c", "d")[idx % 4]
            ans = tf_map.get(str(idx + 1), [])
            row[f"P2_C{q_num}{sub}"] = "".join(TF_MAP[i] for i in ans if i in TF_MAP)

        for q in range(1, 7):
            row[f"P3_C{q}"] = dg_map.get(str(q), "")

        writer.writerow(row)

    return buf.getvalue().encode("utf-8-sig")


with tab_cham:
    uploaded_files = st.file_uploader(
        "Tải lên một hoặc nhiều ảnh phiếu trả lời trắc nghiệm (JPG, PNG, BMP)",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
    )
    gt_upload = st.file_uploader(
        "Tùy chọn: Tải tệp Ground Truth (.JSON) để đối chiếu độ chính xác trực tiếp",
        type=["json"],
        key="gt_uploader_tab1",
    )

    if uploaded_files:
        sig_key = (
            che_do,
            fill_thresh,
            double_ratio,
            tuple((f.name, len(f.getvalue())) for f in uploaded_files),
        )

        if st.session_state.get("cham_sig") != sig_key:
            old_dir = st.session_state.get("cham_temp_dir")
            if old_dir and os.path.isdir(old_dir):
                for root, dirs, files in os.walk(old_dir, topdown=False):
                    for fn in files:
                        try:
                            os.remove(os.path.join(root, fn))
                        except OSError:
                            pass
                    for dn in dirs:
                        try:
                            os.rmdir(os.path.join(root, dn))
                        except OSError:
                            pass
                try:
                    os.rmdir(old_dir)
                except OSError:
                    pass

            temp_dir = tempfile.mkdtemp(prefix="phieu_thpt_")
            processor = ChamPhieuTHPT2025(
                fill_threshold=fill_thresh,
                double_mark_ratio=double_ratio,
                preprocess_mode=che_do,
            )
            results_list = []
            orig_bytes_list = []
            loi_anh = []

            for idx_file, up_file in enumerate(uploaded_files):
                raw_bytes = up_file.getvalue()
                safe_name = os.path.basename(up_file.name)
                in_path = os.path.join(temp_dir, f"{idx_file}_{safe_name}")
                try:
                    with open(in_path, "wb") as f:
                        f.write(raw_bytes)
                    record_raw, _ = processor.xu_ly_mot_phieu(in_path, output_dir=temp_dir)
                    record = _chuan_hoa_record(record_raw, fallback_name=safe_name)
                    record["org"] = safe_name

                    out_path = record.get("out", "")
                    if out_path and os.path.exists(out_path):
                        with open(out_path, "rb") as rf:
                            record["_out_bytes"] = rf.read()
                    else:
                        record["_out_bytes"] = None

                    results_list.append(record)
                    orig_bytes_list.append(raw_bytes)
                except Exception as exc:
                    loi_anh.append(f"Lỗi xử lý ảnh {safe_name}: {exc}")

            st.session_state["cham_sig"] = sig_key
            st.session_state["cham_temp_dir"] = temp_dir
            st.session_state["cham_results"] = results_list
            st.session_state["cham_orig_bytes"] = orig_bytes_list
            st.session_state["cham_loi_anh"] = loi_anh

        results_list = st.session_state.get("cham_results", [])
        orig_bytes_list = st.session_state.get("cham_orig_bytes", [])
        for thong_bao_loi in st.session_state.get("cham_loi_anh", []):
            st.error(thong_bao_loi)
        if not results_list:
            st.warning("Không có phiếu nào được xử lý thành công.")

        exportable_results = [
            {k: v for k, v in item.items() if not str(k).startswith("_") and k != "out"}
            for item in results_list
        ]

        if results_list:
            st.success(f"Đã xử lý hoàn tất {len(results_list)} / {len(uploaded_files)} phiếu trắc nghiệm.")

            col_dl1, col_dl2 = st.columns(2)
            json_str = json.dumps(exportable_results, ensure_ascii=False, indent=2)
            with col_dl1:
                st.download_button(
                    label="Tải về tệp output.json",
                    data=json_str,
                    file_name="output.json",
                    mime="application/json",
                    key="dl_json_truc_tiep",
                    on_click="ignore",
                )
            with col_dl2:
                st.download_button(
                    label="Tải về bảng kết quả (.CSV)",
                    data=tao_csv_tu_ket_qua(exportable_results),
                    file_name="ket_qua_cham_thi_2025.csv",
                    mime="text/csv",
                    key="dl_csv_truc_tiep",
                    on_click="ignore",
                )

            if gt_upload is not None:
                try:
                    gt_data = json.loads(gt_upload.getvalue().decode("utf-8-sig"))
                    gt_rows = danh_gia_ground_truth_tu_du_lieu(exportable_results, gt_data)
                    with st.expander("Kết quả đối chiếu Ground Truth", expanded=True):
                        if gt_rows:
                            st.dataframe(gt_rows, width="stretch")
                        else:
                            st.warning("Không khớp tên tệp nào giữa kết quả chấm và tệp Ground Truth đã tải lên.")
                except Exception as exc:
                    st.error(f"Không đọc được tệp Ground Truth: {exc}")

            st.divider()

            selected_idx = st.selectbox(
                "Chọn phiếu để xem chi tiết kết quả đối chiếu:",
                range(len(results_list)),
                format_func=lambda i: (
                    f"{results_list[i]['org']} | SBD: {results_list[i]['sbd'] or '(Trống)'} "
                    f"| Mã đề: {results_list[i]['mdt'] or '(Trống)'} ({len(results_list[i]['err'])} lỗi)"
                ),
            )

            rec = results_list[selected_idx]
            p1_ok, p1_multi, p1_empty = dem_trang_thai_phan(rec["res"]["fc"])
            p2_ok, p2_multi, p2_empty = dem_trang_thai_phan(rec["res"]["tf"])
            st_info = rec.get("stats", {})

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Số báo danh (SBD)", rec["sbd"] or "(Trống)")
            m2.metric("Mã đề thi (MDT)", rec["mdt"] or "(Trống)")
            m3.metric("Phần I (Hợp lệ / Tô nhiều / Trống)", f"{p1_ok} / {p1_multi} / {p1_empty}")
            m4.metric("Phần II (Hợp lệ / Tô nhiều / Trống)", f"{p2_ok} / {p2_multi} / {p2_empty}")

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Tổng ô được xét", st_info.get("total_bubbles", 0))
            d2.metric("Tổng ô đang tô", st_info.get("marked_bubbles", 0))
            d3.metric("Mục không chắc chắn", st_info.get("uncertain_items", 0))
            d4.metric("Tỷ lệ nhận diện tin cậy", f"{float(st_info.get('reliable_rate', 0.0)) * 100:.1f}%")

            if rec["warn"]:
                st.warning(f"Cảnh báo nhận diện: {rec['warn']}")
            if rec["err"]:
                with st.expander(f"Danh sách lỗi bắt buộc ({len(rec['err'])} lỗi)", expanded=True):
                    for e in rec["err"]:
                        st.error(e)

            c_img1, c_img2 = st.columns(2)
            with c_img1:
                st.subheader("Ảnh phiếu gốc đầu vào")
                st.image(io.BytesIO(orig_bytes_list[selected_idx]), width="stretch")
            with c_img2:
                st.subheader("Kết quả nhận diện (Xanh: Hợp lệ | Đỏ: Tô nhiều ô | Vàng: Không chắc chắn)")
                if rec.get("_out_bytes"):
                    st.image(Image.open(io.BytesIO(rec["_out_bytes"])), width="stretch")
                elif rec.get("out") and os.path.exists(rec["out"]):
                    st.image(Image.open(rec["out"]), width="stretch")
                else:
                    st.warning("Không tìm thấy ảnh kết quả nhận diện.")

            st.subheader("Bảng chi tiết đáp án trích xuất")
            sub1, sub2, sub3, sub4 = st.tabs([
                "Phần I: Nhiều lựa chọn (40 câu)",
                "Phần II: Đúng / Sai (32 ý)",
                "Phần III: Trả lời ngắn (6 câu)",
                "Dữ liệu JSON chuẩn",
            ])

            with sub1:
                lines = ["| Câu | Trạng thái | Đáp án | Chỉ số |", "| :---: | :---: | :---: | :---: |"]
                fc_map = rec["res"]["fc"]
                for k in _sap_xep_keys_so(fc_map):
                    v = fc_map[k]
                    if len(v) == 1 and v[0] in OPT_MAP:
                        st_lbl = "Hợp lệ"
                        ans_str = OPT_MAP[v[0]]
                    elif len(v) > 1:
                        st_lbl = "Tô nhiều ô"
                        ans_str = ", ".join(OPT_MAP[i] for i in v if i in OPT_MAP)
                    else:
                        st_lbl = "Trống / Chờ kiểm tra"
                        ans_str = "(Trống)"
                    lines.append(f"| {k} | {st_lbl} | **{ans_str}** | `{v}` |")
                st.markdown("\n".join(lines))

            with sub2:
                lines = ["| ID | Câu - Ý | Trạng thái | Kết quả | Chỉ số |", "| :---: | :---: | :---: | :---: | :---: |"]
                tf_map = rec["res"]["tf"]
                for k in _sap_xep_keys_so(tf_map):
                    v = tf_map[k]
                    try:
                        idx = int(k) - 1
                        sub_str = f"Câu {idx // 4 + 1} - ý {['a', 'b', 'c', 'd'][idx % 4]}"
                    except (ValueError, TypeError):
                        sub_str = f"Khóa {k}"

                    if len(v) == 1 and v[0] in TF_MAP:
                        st_lbl = "Hợp lệ"
                        ans_str = TF_MAP[v[0]]
                    elif len(v) > 1:
                        st_lbl = "Tô nhiều ô"
                        ans_str = ", ".join(TF_MAP[i] for i in v if i in TF_MAP)
                    else:
                        st_lbl = "Trống / Chờ kiểm tra"
                        ans_str = "(Trống)"
                    lines.append(f"| {k} | {sub_str} | {st_lbl} | **{ans_str}** | `{v}` |")
                st.markdown("\n".join(lines))

            with sub3:
                lines = ["| Câu | Giá trị trích xuất |", "| :---: | :---: |"]
                dg_map = rec["res"]["dg"]
                for k in _sap_xep_keys_so(dg_map):
                    val_str = dg_map[k] if dg_map[k] else "(Trống)"
                    lines.append(f"| {k} | **{val_str}** |")
                st.markdown("\n".join(lines))

            with sub4:
                st.json(exportable_results[selected_idx])

with tab_buoc:
    st.write("Hiển thị kết quả trung gian qua từng bước xử lý ảnh (phục vụ minh họa báo cáo):")
    file_step = st.file_uploader(
        "Chọn 1 ảnh phiếu để xem các bước biến đổi",
        type=["jpg", "jpeg", "png"],
        key="step_up",
    )
    if file_step is not None:
        try:
            with tempfile.TemporaryDirectory(prefix="step_thpt_") as t_dir:
                p_step = os.path.join(t_dir, f"step_{os.path.basename(file_step.name)}")
                with open(p_step, "wb") as f:
                    f.write(file_step.getvalue())
                proc_step = ChamPhieuTHPT2025(
                    fill_threshold=fill_thresh,
                    double_mark_ratio=double_ratio,
                    preprocess_mode=che_do,
                )
                _, dbg = proc_step.xu_ly_mot_phieu(p_step, output_dir=t_dir)
                dbg = dbg if isinstance(dbg, dict) else {}

                s1, s2, s3 = st.columns(3)
                for col, key, cap in [
                    (s1, "gray", "Bước 1: Chuyển ảnh mức xám (Grayscale)"),
                    (s2, "enhanced", "Bước 2: Cân bằng sáng CLAHE & Lọc nhiễu"),
                    (s3, "binary", "Bước 3: Nhị phân hóa tách nét tô (Binary Mask)"),
                ]:
                    if key in dbg and dbg[key] is not None:
                        col.image(dbg[key], caption=cap, width="stretch")
                    else:
                        col.warning(f"Không có dữ liệu ảnh cho {key}")
        except Exception as exc:
            st.error(f"Lỗi minh họa bước xử lý: {exc}")

with tab_hang_loat:
    thu_muc_test = st.text_input("Đường dẫn thư mục chứa tập ảnh Test", value="du_lieu/tap_test")
    thu_muc_out = st.text_input("Thư mục lưu kết quả đầu ra", value="ket_qua")

    if st.button("Chạy chấm toàn bộ thư mục"):
        abs_test = os.path.abspath(thu_muc_test)
        abs_out = os.path.abspath(thu_muc_out)

        ds_anh = []
        if os.path.isdir(abs_test):
            for fn in os.listdir(abs_test):
                full_p = os.path.join(abs_test, fn)
                if os.path.isfile(full_p) and os.path.splitext(fn)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    ds_anh.append(full_p)
        ds_anh = sorted(ds_anh)

        if not ds_anh:
            st.error(f"Không tìm thấy ảnh nào trong thư mục: {abs_test}")
        else:
            os.makedirs(abs_out, exist_ok=True)
            proc_batch = ChamPhieuTHPT2025(
                fill_threshold=fill_thresh,
                double_mark_ratio=double_ratio,
                preprocess_mode=che_do,
            )
            tat_ca_kq = []
            bang_tk = []
            prog = st.progress(0)

            for i, img_p in enumerate(ds_anh):
                fname = os.path.basename(img_p)
                try:
                    res_raw, _ = proc_batch.xu_ly_mot_phieu(img_p, output_dir=abs_out)
                    res_item = _chuan_hoa_record(res_raw, fallback_name=fname)
                    tat_ca_kq.append(res_item)

                    p1_ok, p1_multi, _ = dem_trang_thai_phan(res_item["res"]["fc"])
                    p2_ok, p2_multi, _ = dem_trang_thai_phan(res_item["res"]["tf"])
                    p3_ok = sum(1 for v in res_item["res"]["dg"].values() if v != "")

                    bang_tk.append({
                        "Tên ảnh": fname,
                        "SBD": res_item["sbd"],
                        "Mã đề": res_item["mdt"],
                        "Phần I (Hợp lệ/Nhiều)": f"{p1_ok}/{p1_multi}",
                        "Phần II (Hợp lệ/Nhiều)": f"{p2_ok}/{p2_multi}",
                        "Phần III": f"{p3_ok}/6",
                        "Không chắc chắn": res_item.get("stats", {}).get("uncertain_items", 0),
                        "Số lỗi": len(res_item["err"]),
                        "Ghi chú": res_item["warn"],
                    })
                except Exception as exc:
                    bang_tk.append({
                        "Tên ảnh": fname,
                        "SBD": "ERR",
                        "Mã đề": "ERR",
                        "Phần I (Hợp lệ/Nhiều)": "0/0",
                        "Phần II (Hợp lệ/Nhiều)": "0/0",
                        "Phần III": "0/6",
                        "Không chắc chắn": 0,
                        "Số lỗi": 1,
                        "Ghi chú": f"Lỗi xử lý: {exc}",
                    })
                prog.progress((i + 1) / len(ds_anh))

            json_path = os.path.join(abs_out, "output.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(tat_ca_kq, f, ensure_ascii=False, indent=2)

            csv_path = os.path.join(abs_out, "ket_qua_cham_thi_2025.csv")
            with open(csv_path, "wb") as f:
                f.write(tao_csv_tu_ket_qua(tat_ca_kq))

            st.success(f"Đã xử lý {len(tat_ca_kq)} / {len(ds_anh)} phiếu.")
            st.caption(f"Đã lưu JSON tại: `{json_path}` | CSV tại: `{csv_path}`")
            st.dataframe(bang_tk, width="stretch")
            st.download_button(
                "Tải về tệp output.json",
                data=json.dumps(tat_ca_kq, ensure_ascii=False, indent=2),
                file_name="output.json",
                mime="application/json",
                key="dl_json_hang_loat",
                on_click="ignore",
            )
