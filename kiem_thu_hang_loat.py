import csv
import glob
import json
import os
import time

from ma_nguon.xu_ly_anh import ChamPhieuTHPT2025

OPT_MAP = {0: "A", 1: "B", 2: "C", 3: "D"}
TF_MAP = {0: "Đúng", 1: "Sai"}

SUMMARY_FIELDNAMES = [
    "Ten_Anh",
    "SBD",
    "Ma_De",
    "Phan_I_HopLe",
    "Phan_I_ToNhieu",
    "Phan_I_BoTrong",
    "Phan_II_HopLe",
    "Phan_II_ToNhieu",
    "Phan_II_BoTrong",
    "Phan_III",
    "Khong_Chac_Chan",
    "So_Loi",
    "Thoi_Gian_ms",
    "Ghi_Chu",
]

GT_FIELDNAMES = [
    "Ten_Anh",
    "SBD_Match(%)",
    "MaDe_Match(%)",
    "P1_Exact_Item_Acc(%)",
    "P1_Option_Acc(%)",
    "P1_Option_Prec(%)",
    "P1_Option_Rec(%)",
    "P1_Option_F1(%)",
    "P1_Option_Err(%)",
    "P2_Exact_Item_Acc(%)",
    "P2_Label_Acc(%)",
    "P2_Label_Prec(%)",
    "P2_Label_Rec(%)",
    "P2_Label_F1(%)",
    "P2_Label_Err(%)",
    "P3_Exact_Item_Acc(%)",
]


def _chuan_hoa_map_list(raw_map):
    out = {}
    if not isinstance(raw_map, dict):
        return out
    for k, v in raw_map.items():
        if isinstance(v, (list, tuple, set)):
            out[str(k)] = list(v)
        else:
            out[str(k)] = []
    return out


def _chuan_hoa_map_str(raw_map):
    out = {}
    if not isinstance(raw_map, dict):
        return out
    for k, v in raw_map.items():
        out[str(k)] = "" if v is None else str(v)
    return out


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


def _tinh_chi_so_phan(pred_map, gt_map, keys, n_options):
    """Chỉ số mức lựa chọn: mỗi câu/ý có n_options ô (4 cho Phần I, 2 cho Phần II)."""
    p_norm = _chuan_hoa_map_list(pred_map)
    g_norm = _chuan_hoa_map_list(gt_map)

    exact_matches = 0
    tp = fp = fn = tn = 0

    for k in keys:
        key_s = str(k)
        p_set = set(p_norm.get(key_s, []))
        g_set = set(g_norm.get(key_s, []))

        if p_set == g_set:
            exact_matches += 1

        tp += len(p_set & g_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)
        tn += n_options - len(p_set | g_set)   # ô không tô ở cả dự đoán lẫn đáp án

    n_keys = len(keys)
    exact_acc = (exact_matches / float(n_keys)) if n_keys > 0 else 0.0

    denom_acc = tp + fp + fn + tn
    acc = (tp + tn) / float(denom_acc) if denom_acc > 0 else 0.0
    # Không có ô nào cần tìm và không dự đoán ô nào -> coi là hoàn hảo, không phải 0
    prec = tp / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / float(tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2 * prec * rec / float(prec + rec)) if (prec + rec) > 0 else 0.0
    err_rate = 1.0 - acc

    return {
        "Exact_Item_Acc": round(exact_acc * 100, 2),
        "Accuracy": round(acc * 100, 2),
        "Precision": round(prec * 100, 2),
        "Recall": round(rec * 100, 2),
        "F1": round(f1 * 100, 2),
        "Error_Rate": round(err_rate * 100, 2),
    }


def danh_gia_ground_truth_tu_du_lieu(all_results, gt_data):
    if not isinstance(gt_data, list):
        return []

    gt_by_name = {}
    for item in gt_data:
        if not isinstance(item, dict):
            continue
        key = os.path.basename(str(item.get("org", "")))
        if key:
            gt_by_name[key] = _chuan_hoa_record(item, fallback_name=key)

    fc_keys = [str(i) for i in range(1, 41)]
    tf_keys = [str(i) for i in range(1, 33)]
    dg_keys = [str(i) for i in range(1, 7)]

    metrics_rows = []
    for raw_pred in all_results:
        pred = _chuan_hoa_record(raw_pred)
        fname = os.path.basename(pred.get("org", ""))
        gt = gt_by_name.get(fname)
        if not gt:
            continue

        m_fc = _tinh_chi_so_phan(pred["res"]["fc"], gt["res"]["fc"], fc_keys, 4)
        m_tf = _tinh_chi_so_phan(pred["res"]["tf"], gt["res"]["tf"], tf_keys, 2)

        dg_correct = sum(
            1
            for k in dg_keys
            if pred["res"]["dg"].get(k, "").strip() == gt["res"]["dg"].get(k, "").strip()
        )
        dg_acc = round(dg_correct / 6.0 * 100, 2)

        sbd_ok = 100.0 if pred.get("sbd") == gt.get("sbd") else 0.0
        mdt_ok = 100.0 if pred.get("mdt") == gt.get("mdt") else 0.0

        metrics_rows.append({
            "Ten_Anh": fname,
            "SBD_Match(%)": sbd_ok,
            "MaDe_Match(%)": mdt_ok,
            "P1_Exact_Item_Acc(%)": m_fc["Exact_Item_Acc"],
            "P1_Option_Acc(%)": m_fc["Accuracy"],
            "P1_Option_Prec(%)": m_fc["Precision"],
            "P1_Option_Rec(%)": m_fc["Recall"],
            "P1_Option_F1(%)": m_fc["F1"],
            "P1_Option_Err(%)": m_fc["Error_Rate"],
            "P2_Exact_Item_Acc(%)": m_tf["Exact_Item_Acc"],
            "P2_Label_Acc(%)": m_tf["Accuracy"],
            "P2_Label_Prec(%)": m_tf["Precision"],
            "P2_Label_Rec(%)": m_tf["Recall"],
            "P2_Label_F1(%)": m_tf["F1"],
            "P2_Label_Err(%)": m_tf["Error_Rate"],
            "P3_Exact_Item_Acc(%)": dg_acc,
        })

    return metrics_rows


def danh_gia_ground_truth(all_results, gt_path):
    if not gt_path or not os.path.exists(gt_path):
        return []

    with open(gt_path, "r", encoding="utf-8-sig") as f:
        gt_data = json.load(f)

    return danh_gia_ground_truth_tu_du_lieu(all_results, gt_data)


def _tao_dong_chi_tiet(res_item):
    rec = _chuan_hoa_record(res_item)
    fc_map = rec["res"]["fc"]
    tf_map = rec["res"]["tf"]
    dg_map = rec["res"]["dg"]

    row = {
        "Ten_Anh": os.path.basename(rec["org"]),
        "SBD": rec["sbd"],
        "Ma_De": rec["mdt"],
    }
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
    return row


def chay_kiem_thu(
    input_dir="du_lieu/tap_test",
    output_dir="ket_qua",
    fill_threshold=0.22,
    double_mark_ratio=0.78,
    preprocess_mode="clahe_gaussian",
    ground_truth_path=None,
):
    abs_input = os.path.abspath(input_dir)
    abs_output = os.path.abspath(output_dir)

    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG", "*.BMP")
    image_paths = []
    for ext in exts:
        image_paths.extend(glob.glob(os.path.join(abs_input, ext)))
    image_paths = sorted(set(image_paths))

    if not image_paths:
        print(f"[CẢNH BÁO] Không tìm thấy ảnh nào trong thư mục: {abs_input}")
        return [], []

    os.makedirs(abs_output, exist_ok=True)
    processor = ChamPhieuTHPT2025(
        fill_threshold=fill_threshold,
        double_mark_ratio=double_mark_ratio,
        preprocess_mode=preprocess_mode,
    )

    all_results = []
    summary_rows = []
    detail_rows = []

    for img_path in image_paths:
        fname = os.path.basename(img_path)
        t0 = time.time()
        try:
            res_raw, _ = processor.xu_ly_mot_phieu(img_path, output_dir=abs_output)
            elapsed_ms = round((time.time() - t0) * 1000, 2)
            res_obj = _chuan_hoa_record(res_raw, fallback_name=fname)
            all_results.append(res_obj)

            fc_vals = res_obj["res"]["fc"].values()
            tf_vals = res_obj["res"]["tf"].values()
            dg_vals = res_obj["res"]["dg"].values()

            fc_ok = sum(1 for v in fc_vals if len(v) == 1)
            fc_multi = sum(1 for v in fc_vals if len(v) > 1)
            fc_empty = sum(1 for v in fc_vals if len(v) == 0)

            tf_ok = sum(1 for v in tf_vals if len(v) == 1)
            tf_multi = sum(1 for v in tf_vals if len(v) > 1)
            tf_empty = sum(1 for v in tf_vals if len(v) == 0)

            dg_ok = sum(1 for v in dg_vals if v != "")

            summary_rows.append({
                "Ten_Anh": fname,
                "SBD": res_obj["sbd"],
                "Ma_De": res_obj["mdt"],
                "Phan_I_HopLe": f"{fc_ok}/40",
                "Phan_I_ToNhieu": fc_multi,
                "Phan_I_BoTrong": fc_empty,
                "Phan_II_HopLe": f"{tf_ok}/32",
                "Phan_II_ToNhieu": tf_multi,
                "Phan_II_BoTrong": tf_empty,
                "Phan_III": f"{dg_ok}/6",
                "Khong_Chac_Chan": res_obj.get("stats", {}).get("uncertain_items", 0),
                "So_Loi": len(res_obj["err"]),
                "Thoi_Gian_ms": elapsed_ms,
                "Ghi_Chu": res_obj["warn"],
            })
            detail_rows.append(_tao_dong_chi_tiet(res_obj))
        except Exception as exc:
            elapsed_ms = round((time.time() - t0) * 1000, 2)
            summary_rows.append({
                "Ten_Anh": fname,
                "SBD": "ERR",
                "Ma_De": "ERR",
                "Phan_I_HopLe": "0/40",
                "Phan_I_ToNhieu": 0,
                "Phan_I_BoTrong": 0,
                "Phan_II_HopLe": "0/32",
                "Phan_II_ToNhieu": 0,
                "Phan_II_BoTrong": 0,
                "Phan_III": "0/6",
                "Khong_Chac_Chan": 0,
                "So_Loi": 1,
                "Thoi_Gian_ms": elapsed_ms,
                "Ghi_Chu": f"Lỗi xử lý: {exc}",
            })

    json_path = os.path.join(abs_output, "output.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    csv_path = os.path.join(abs_output, "tong_hop_kiem_thu.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)

    if detail_rows:
        detail_fieldnames = list(detail_rows[0].keys())
        detail_csv_path = os.path.join(abs_output, "chi_tiet_dap_an.csv")
        with open(detail_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=detail_fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(detail_rows)
    else:
        detail_csv_path = None

    gt_rows = danh_gia_ground_truth(all_results, ground_truth_path)
    if gt_rows:
        gt_csv_path = os.path.join(abs_output, "danh_gia_do_chinh_xac.csv")
        with open(gt_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=GT_FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(gt_rows)
        print(f" - Đánh giá Ground Truth: {gt_csv_path}")

    print(f"[HOÀN THÀNH] Đã xử lý {len(all_results)}/{len(image_paths)} phiếu.")
    print(f" - Tệp JSON chuẩn   : {json_path}")
    print(f" - Bảng thống kê    : {csv_path}")
    if detail_csv_path:
        print(f" - Bảng chi tiết    : {detail_csv_path}")
    return all_results, gt_rows


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Chấm hàng loạt phiếu THPT 2025")
    ap.add_argument("--input", default="du_lieu/tap_test", help="Thư mục ảnh phiếu")
    ap.add_argument("--output", default="ket_qua", help="Thư mục kết quả")
    ap.add_argument("--ground-truth", default=None, help="Tệp ground truth .json để đối chiếu")
    ap.add_argument("--fill-threshold", type=float, default=0.22)
    args = ap.parse_args()
    chay_kiem_thu(
        input_dir=args.input,
        output_dir=args.output,
        fill_threshold=args.fill_threshold,
        ground_truth_path=args.ground_truth,
    )
