import os
import cv2
import numpy as np
class ChamPhieuTHPT2025:
    STD_W = 1654
    STD_H = 2339
    def __init__(
        self,
        fill_threshold=0.22,
        double_mark_ratio=0.78,
        preprocess_mode="clahe_gaussian",
    ):
        self.fill_threshold = float(fill_threshold)
        self.double_mark_ratio = float(double_mark_ratio)
        self.preprocess_mode = preprocess_mode
    def _tien_xu_ly(self, img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if self.preprocess_mode == "clahe_gaussian":
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            enhanced = cv2.GaussianBlur(enhanced, (5, 5), 0)
        elif self.preprocess_mode == "gaussian":
            enhanced = cv2.GaussianBlur(gray, (5, 5), 0)
        else:
            enhanced = gray.copy()
        binary = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            35,
            12,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        return gray, enhanced, binary
    def _tim_vach_dinh_vi_phai(self, binary):
        h, w = binary.shape
        x_start = int(w * 0.90)
        roi = binary[:, x_start:]
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centers = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if (
                cw >= int(w * 0.012)
                and cw <= int(w * 0.045)
                and ch >= int(h * 0.004)
                and ch <= int(h * 0.022)
                and area > 40
            ):
                centers.append((x_start + x + cw / 2.0, y + ch / 2.0))
        if len(centers) < 8:
            return None
        centers.sort(key=lambda pt: pt[1])
        pts = np.array(centers, dtype=np.float32)
        vy, vx, y0, x0 = cv2.fitLine(
            np.column_stack([pts[:, 1], pts[:, 0]]),
            cv2.DIST_L2,
            0,
            0.01,
            0.01,
        )
        angle_rad = np.arctan2(float(vx[0]), float(vy[0]))
        angle_deg = float(np.degrees(angle_rad))
        return angle_deg, pts
    def _can_chinh_du_phong(self, img_bgr):
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        angle_deg = 0.0
        markers_info = self._tim_vach_dinh_vi_phai(inv)
        if markers_info is not None:
            est_angle, _ = markers_info
            if abs(est_angle) <= 15.0:
                angle_deg = -est_angle
        if abs(angle_deg) > 0.15:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
            img_bgr = cv2.warpAffine(
                img_bgr,
                M,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        goc_x = goc_y = 0
        gray_rot = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, inv_rot = cv2.threshold(gray_rot, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(inv_rot)
        if coords is not None:
            x, y, bw, bh = cv2.boundingRect(coords)
            if bw > int(w * 0.65) and bh > int(h * 0.65):
                pad_x = int(bw * 0.025)
                pad_y = int(bh * 0.025)
                x0 = max(0, x - pad_x)
                y0 = max(0, y - pad_y)
                x1 = min(w, x + bw + pad_x)
                y1 = min(h, y + bh + pad_y)
                img_bgr = img_bgr[y0:y1, x0:x1]
                goc_x, goc_y = x0, y0

        M_tong = np.eye(3)
        if abs(angle_deg) > 0.15:
            M_tong = np.vstack([M, [0, 0, 1]])
        ch, cw = img_bgr.shape[:2]
        M_tong = np.diag([self.STD_W / cw, self.STD_H / ch, 1.0]) @ np.array(
            [[1, 0, -goc_x], [0, 1, -goc_y], [0, 0, 1]], np.float64) @ M_tong
        warped = cv2.resize(img_bgr, (self.STD_W, self.STD_H), interpolation=cv2.INTER_AREA)
        return warped, angle_deg, M_tong
    def _chuan_hoa_nen(self, gray):
        nen = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        nen = cv2.GaussianBlur(nen, (0, 0), 8)
        return np.clip(gray.astype(np.float32) / np.maximum(nen, 1) * 235.0, 0, 255).astype(np.uint8)
    def _do_do_dam_o(self, binary, gray, cx, cy, r, escala=0.35):
        h, w = binary.shape
        x0 = max(0, int(round(cx - r)))
        y0 = max(0, int(round(cy - r)))
        x1 = min(w, int(round(cx + r)) + 1)
        y1 = min(h, int(round(cy + r)) + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        inner_mask = dist2 <= (r * 0.72) ** 2
        if not np.any(inner_mask):
            return 0.0
        fill_bin = float(np.mean(binary[y0:y1, x0:x1][inner_mask] > 0))
        inner_gray = float(np.mean(gray[y0:y1, x0:x1].astype(np.float32)[inner_mask]))
        darkness = max(0.0, min(1.0, (235.0 - inner_gray) / 235.0 / escala))
        return 0.75 * darkness + 0.25 * fill_bin
    def _tinh_chinh_tam_o(self, binary, cx, cy, r):
        best_cx, best_cy = cx, cy
        best_score = -1.0
        h, w = binary.shape
        for dx, dy in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (2, -2), (-2, 2), (2, 2)):
            nx, ny = cx + dx, cy + dy
            x0 = max(0, int(nx - r))
            y0 = max(0, int(ny - r))
            x1 = min(w, int(nx + r) + 1)
            y1 = min(h, int(ny + r) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            d2 = (xx - nx) ** 2 + (yy - ny) ** 2
            ring = (d2 <= r ** 2) & (d2 >= (r * 0.65) ** 2)
            if np.any(ring):
                score = float(np.mean(binary[y0:y1, x0:x1][ring] > 0))
                if score > best_score + 0.02: 
                    best_score = score
                    best_cx, best_cy = nx, ny
        return best_cx, best_cy
    def _danh_gia_cum_o(self, scores, nguong=None):
        if not scores:
            return [], False
        thr = self.fill_threshold if nguong is None else float(nguong)
        max_s = max(scores)
        if max_s < thr:
            uncertain = max_s >= (thr * 0.80)
            return [], uncertain
        selected = []
        for idx, sc in enumerate(scores):
            if sc >= thr and sc >= max_s * self.double_mark_ratio:
                selected.append(idx)
        uncertain = False
        if len(selected) > 1:
            uncertain = True
        if len(selected) == 1:
            sorted_s = sorted(scores, reverse=True)
            if len(sorted_s) > 1 and sorted_s[1] >= max_s * (self.double_mark_ratio * 0.90):
                uncertain = True
            if max_s < thr * 1.15:
                uncertain = True
        return selected, uncertain
    def _ve_ket_qua_cum(self, vis, centers, radius, selected, uncertain, loi=False):
        for idx, (cx, cy) in enumerate(centers):
            pt = (int(round(cx)), int(round(cy)))
            rad = int(round(radius))
            if idx in selected:
                if len(selected) > 1 or loi:
                    color = (0, 0, 255)      
                elif uncertain:
                    color = (0, 215, 255)   
                else:
                    color = (0, 200, 0)   
                cv2.circle(vis, pt, rad + 2, color, 2)
            elif uncertain and len(selected) <= 1:
                cv2.circle(vis, pt, rad, (0, 215, 255), 1)
    R_STD = 12.5
    GOC_DICH = ((60.0, 70.0), (1594.0, 70.0), (1594.0, 2269.0), (60.0, 2269.0))
    SBD_X = [1217.5, 1249.0, 1280.7, 1312.5, 1343.9, 1375.1]
    MDT_X = [1463.6, 1494.8, 1526.2]
    SBD_Y = [250.5, 294.8, 339.4, 385.3, 430.8, 476.8, 522.7, 568.0, 614.6, 660.7]
    P1_X = [
        [190.3, 255.9, 322.4, 387.5],
        [563.4, 628.7, 694.2, 758.2],
        [930.3, 995.3, 1060.8, 1125.2],
        [1299.5, 1364.7, 1429.5, 1494.2],
    ]
    P1_Y = [838.0 + i * (1193.5 - 838.0) / 9.0 for i in range(10)]
    P2_X = [
        ([190.0, 253.2], [320.5, 387.8]),
        ([560.0, 622.2], [689.5, 755.5]),
        ([927.2, 989.0], [1055.5, 1122.0]),
        ([1296.5, 1359.0], [1425.5, 1491.2]),
    ]
    P2_Y = [1395.6, 1435.6, 1476.2, 1516.0]
    P3_X = [
        [182.7, 222.0, 261.2, 299.1],
        [417.5, 456.5, 496.3, 535.7],
        [653.6, 692.5, 731.0, 770.2],
        [887.0, 925.9, 964.9, 1003.9],
        [1121.3, 1161.0, 1200.2, 1240.0],
        [1357.7, 1396.6, 1435.7, 1474.2],
    ]
    P3_Y = [1744.5, 1784.0] + [1825.0 + k * 40.1 for k in range(10)]
    def _tim_goc_dinh_vi(self, img_bgr):
        h, w = img_bgr.shape[:2]
        g = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 20)
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts = []
        for c in cnts:
            a = cv2.contourArea(c)
            if a < 20:
                continue
            (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
            L, S = max(rw, rh), min(rw, rh)
            if S <= 0:
                continue
            if (0.012 * w <= L <= 0.05 * w and 0.003 * w <= S <= 0.016 * w
                    and L / S >= 1.5 and a / (L * S) >= 0.75):
                pts.append((cx, cy))
        if len(pts) < 8:
            return None, len(pts)
        P = np.array(pts, np.float32)
        tl = P[np.argmin(P[:, 0] + P[:, 1])]
        tr = P[np.argmin((w - P[:, 0]) + P[:, 1])]
        bl = P[np.argmin(P[:, 0] + (h - P[:, 1]))]
        br = P[np.argmax(P[:, 0] + P[:, 1])]
        c = {"tl": tl, "tr": tr, "br": br, "bl": bl}
        dx, dy = 0.06 * w, 0.08 * h
        bad = set()
        if abs(c["tl"][0] - c["bl"][0]) > dx:
            bad |= {"tl", "bl"}
        if abs(c["tr"][0] - c["br"][0]) > dx:
            bad |= {"tr", "br"}
        if abs(c["tl"][1] - c["tr"][1]) > dy:
            bad |= {"tl", "tr"}
        if abs(c["bl"][1] - c["br"][1]) > dy:
            bad |= {"bl", "br"}
        if bad:
            sai = None
            ung_vien = {
                "bl": abs(c["bl"][0] - c["tl"][0]) / max(dx, 1) + abs(c["bl"][1] - c["br"][1]) / max(dy, 1),
                "br": abs(c["br"][0] - c["tr"][0]) / max(dx, 1) + abs(c["bl"][1] - c["br"][1]) / max(dy, 1),
                "tl": abs(c["tl"][0] - c["bl"][0]) / max(dx, 1) + abs(c["tl"][1] - c["tr"][1]) / max(dy, 1),
                "tr": abs(c["tr"][0] - c["br"][0]) / max(dx, 1) + abs(c["tl"][1] - c["tr"][1]) / max(dy, 1),
            }
            sai = max(bad, key=lambda k: ung_vien[k])
            chuoi = {"tl": ("tr", "bl", "br"), "tr": ("tl", "br", "bl"),
                     "br": ("tr", "bl", "tl"), "bl": ("tl", "br", "tr")}
            a, b, opp = chuoi[sai]
            c[sai] = c[a] + c[b] - c[opp]    
            tl, tr, br, bl = c["tl"], c["tr"], c["br"], c["bl"]
            self._goc_dung_lai = sai
        quad = np.array([c["tl"], c["tr"], c["br"], c["bl"]], np.float32)
        tl, tr, bl = quad[0], quad[1], quad[3]
        wd = np.linalg.norm(tr - tl)
        ht = np.linalg.norm(bl - tl)
        if ht < 1 or not (0.55 <= wd / ht <= 0.85):
            return None, len(pts)
        if (abs(quad[0][0] - quad[3][0]) > dx or abs(quad[1][0] - quad[2][0]) > dx
                or abs(quad[0][1] - quad[1][1]) > dy or abs(quad[3][1] - quad[2][1]) > dy):
            return None, len(pts)
        return quad, len(pts)
    def _toa_do_mau(self):
        """Toạ độ chuẩn của TẤT CẢ ô tròn trên phiếu."""
        pts = [(x, y) for x in self.SBD_X + self.MDT_X for y in self.SBD_Y]
        pts += [(x, y) for blk in self.P1_X for x in blk for y in self.P1_Y]
        pts += [(x, y) for blk in self.P2_X for cau in blk for x in cau for y in self.P2_Y]
        for xs in self.P3_X:
            pts.append((xs[0], self.P3_Y[0]))
            pts += [(xs[1], self.P3_Y[1]), (xs[2], self.P3_Y[1])]
            pts += [(x, y) for x in xs for y in self.P3_Y[2:]]
        return np.array(pts, np.float32)

    def _kiem_tra_mau_phieu(self):
        """Từ chối phiếu có bố cục khác mẫu, tránh chấm nhầm chữ in thành ô tô."""
        phan = {
            "I": [(x, y) for b in self.P1_X for x in b for y in self.P1_Y],
            "II": [(x, y) for b in self.P2_X for c in b for x in c for y in self.P2_Y],
            "III": [(x, y) for b in self.P3_X for x in b for y in self.P3_Y[2:]],
        }
        sai = []
        for ten, pts in phan.items():
            a = np.rint(np.array(pts)).astype(int)
            if float(np.mean(self._dt[a[:, 1], a[:, 0]] <= 8)) < 0.6:
                sai.append(ten)
        if sai:
            raise ValueError(
                "Phiếu không đúng mẫu được hỗ trợ hoặc ảnh quá mờ/lệch "
                f"(không khớp Phần {', '.join(sai)}), nên không chấm."
            )

    def _can_toan_phieu(self, warped):
        """Tìm phép biến đổi mẫu -> ảnh đã nắn dựa trên toàn bộ ô tròn.

        Bố cục cả phiếu là duy nhất nên không bị nhầm sang cột/hàng kế bên.
        """
        circles = self._do_cac_o_tron(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
        if circles is None or len(circles) < 150:
            return None
        cc = circles[:, :2].astype(np.float32)
        dt = self._tao_ban_do_khoang_cach(circles)
        tpl = self._toa_do_mau()
        tam = np.array([self.STD_W / 2.0, self.STD_H / 2.0], np.float32)
        dx = np.arange(-200, 201, 5)
        dy = np.arange(-150, 151, 5)
        best = (1e9, None)
        for sx in np.arange(0.86, 1.141, 0.02):
            for sy in (0.96, 0.98, 1.0, 1.02, 1.04):
                q = (tpl - tam) * np.array([sx, sy], np.float32) + tam
                px = np.clip(np.rint(q[:, 0][None, :] + dx[:, None]).astype(int), 0, self.STD_W - 1)
                py = np.clip(np.rint(q[:, 1][None, :] + dy[:, None]).astype(int), 0, self.STD_H - 1)
                cost = np.minimum(dt[py[:, None, :], px[None, :, :]], 15.0).mean(axis=2)
                iy, ix = np.unravel_index(int(np.argmin(cost)), cost.shape)
                if cost[iy, ix] < best[0]:
                    best = (cost[iy, ix], q + np.array([dx[ix], dy[iy]], np.float32))
        cur, H = best[1], None
        for tol in (26.0, 18.0, 12.0, 8.0, 6.0):
            d = np.linalg.norm(cur[:, None, :] - cc[None, :, :], axis=2)
            j = d.argmin(axis=1)
            m = d[np.arange(len(cur)), j] <= tol
            if int(m.sum()) < 120:
                break
            H_moi, _ = cv2.findHomography(tpl[m], cc[j[m]], cv2.RANSAC, 4.0)
            if H_moi is None:
                break
            H = H_moi
            cur = cv2.perspectiveTransform(tpl[None], H)[0]
        if H is None:
            return None
        d = np.linalg.norm(cur[:, None, :] - cc[None, :, :], axis=2).min(axis=1)
        return H if float(np.mean(d <= 6.0)) >= 0.6 else None

    def _can_chinh_phieu(self, img_bgr):
        warped, angle, canh_bao, M = self._nan_theo_vach(img_bgr)
        H = self._can_toan_phieu(warped)
        if H is not None:
            # Nắn lại từ ảnh GỐC để không mất phần bị đẩy ra ngoài khung ở lần nắn đầu
            warped = cv2.warpPerspective(
                img_bgr, np.linalg.inv(H) @ M, (self.STD_W, self.STD_H),
                flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255),
            )
            goc = cv2.perspectiveTransform(
                self._toa_do_mau()[None], np.linalg.inv(np.linalg.inv(H) @ M))[0]
            h, w = img_bgr.shape[:2]
            ngoai = (goc[:, 0] < 8) | (goc[:, 1] < 8) | (goc[:, 0] > w - 9) | (goc[:, 1] > h - 9)
            self._so_o_bi_cat = int(ngoai.sum())
        else:
            canh_bao = (canh_bao + " Không căn được theo lưới ô tròn, cần kiểm tra thủ công.").strip()
        return warped, angle, canh_bao

    def _nan_theo_vach(self, img_bgr):
        self._goc_dung_lai = None
        quad, n = self._tim_goc_dinh_vi(img_bgr)
        if quad is None:
            warped, ang, M = self._can_chinh_du_phong(img_bgr)
            return warped, ang, (
                f"Không tìm đủ 4 vạch định vị ở góc phiếu (thấy {n} vạch); "
                "dùng phương án dự phòng, kết quả có thể kém tin cậy."
            ), M
        dst = np.array(self.GOC_DICH, np.float32)
        M = cv2.getPerspectiveTransform(quad, dst)
        warped = cv2.warpPerspective(
            img_bgr, M, (self.STD_W, self.STD_H),
            flags=cv2.INTER_AREA if img_bgr.shape[1] > self.STD_W else cv2.INTER_LINEAR,
            borderValue=(255, 255, 255),
        )
        d = quad[1] - quad[0]
        angle = float(np.degrees(np.arctan2(d[1], d[0])))
        canh_bao = ""
        if self._goc_dung_lai:
            ten = {"tl": "trên-trái", "tr": "trên-phải", "bl": "dưới-trái", "br": "dưới-phải"}[self._goc_dung_lai]
            canh_bao = f"Vạch định vị góc {ten} bị che/mất (logo, cắt ảnh), đã dựng lại từ 3 góc còn lại."
        return warped, angle, canh_bao, M
    def _do_cac_o_tron(self, gray):
        g = cv2.medianBlur(gray, 3)
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                             param1=80, param2=20, minRadius=10, maxRadius=17)
        if c is None or len(c[0]) < 520:
            tang = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
            c2 = cv2.HoughCircles(tang, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                                  param1=45, param2=15, minRadius=10, maxRadius=15)
            if c2 is not None and (c is None or len(c2[0]) > len(c[0])):
                c = c2
        return None if c is None else c[0]
    def _tao_ban_do_khoang_cach(self, circles):
        m = np.full((self.STD_H, self.STD_W), 255, np.uint8)
        if circles is not None:
            for x, y in circles[:, :2]:
                xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < self.STD_W and 0 <= yi < self.STD_H:
                    m[yi, xi] = 0
        return cv2.distanceTransform(m, cv2.DIST_L2, 3)
    def _can_khoi(self, circles, pts):
        pts = np.asarray(pts, np.float32)
        if circles is None or len(circles) < 4 or getattr(self, "_dt", None) is None:
            return pts, False
        dt = self._dt
        H, W = dt.shape
        offs = np.arange(-18, 19, 3, dtype=np.float32)
        DX, DY = np.meshgrid(offs, offs)
        DX, DY = DX.ravel(), DY.ravel()
        px = np.clip(np.rint(pts[None, :, 0] + DX[:, None]).astype(int), 0, W - 1)
        py = np.clip(np.rint(pts[None, :, 1] + DY[:, None]).astype(int), 0, H - 1)
        cost = np.minimum(dt[py, px], 20.0).mean(axis=1) + 0.03 * np.hypot(DX, DY)
        k = int(np.argmin(cost))
        if cost[k] > 15.0:
            return pts, False
        cur = pts + np.array([DX[k], DY[k]], np.float32)
        cc = circles[:, :2].astype(np.float32)
        for tol in (14.0, 10.0, 8.0):
            d = np.linalg.norm(cur[:, None, :] - cc[None, :, :], axis=2)
            j = d.argmin(axis=1)
            m = d[np.arange(len(cur)), j] <= tol
            if int(m.sum()) < max(4, int(0.3 * len(cur))):
                break
            M, _ = cv2.estimateAffinePartial2D(pts[m], cc[j[m]], method=cv2.LMEDS)
            if M is None:
                break
            s = float(np.hypot(M[0, 0], M[1, 0]))
            if not (0.9 <= s <= 1.1):
                break
            cur = (pts @ M[:, :2].T + M[:, 2]).astype(np.float32)
        d = np.linalg.norm(cur[:, None, :] - cc[None, :, :], axis=2).min(axis=1)
        ok = float(np.mean(d <= 6.0)) >= 0.5
        return cur, ok
    def xu_ly_mot_phieu(self, image_path, output_dir="ket_qua"):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {image_path}")
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Không thể giải mã tệp ảnh: {image_path}")
        self._so_o_bi_cat = 0
        warped, angle_deg, canh_bao_goc = self._can_chinh_phieu(img_bgr)
        gray, enhanced, binary = self._tien_xu_ly(warped)
        gray_n = self._chuan_hoa_nen(gray)
        circles = self._do_cac_o_tron(gray)
        self._dt = self._tao_ban_do_khoang_cach(circles)
        self._kiem_tra_mau_phieu()
        vis = warped.copy()
        r = self.R_STD
        total_bubbles = 0
        marked_bubbles = 0
        uncertain_items = 0
        errors = []
        warnings = []
        khoi_loi = []
        if canh_bao_goc:
            warnings.append(canh_bao_goc)
        elif abs(angle_deg) > 3.0:
            warnings.append(f"Ảnh nghiêng {angle_deg:.1f}°, đã tự động nắn chỉnh.")
        def luoi(xs, ys, ten):
            """Lưới (len(ys), len(xs), 2) đã bám theo ô tròn trên ảnh."""
            X, Y = np.meshgrid(xs, ys)
            pts = np.stack([X.ravel(), Y.ravel()], axis=1)
            loc, ok = self._can_khoi(circles, pts)
            if not ok:
                khoi_loi.append(ten)
            return loc.reshape(len(ys), len(xs), 2)
        def cham(cx0, cy0, escala=0.35):
            cx, cy = self._tinh_chinh_tam_o(binary, float(cx0), float(cy0), r)
            return (cx, cy), self._do_do_dam_o(binary, gray_n, cx, cy, r, escala)
        def cot_chu_so(grid, ten, nhan):
            nonlocal total_bubbles, marked_bubbles, uncertain_items
            digits = []
            for col_i in range(grid.shape[1]):
                centers, scores = [], []
                for row_i in range(grid.shape[0]):
                    c, sc = cham(*grid[row_i, col_i], escala=1.0)
                    centers.append(c)
                    scores.append(sc)
                    total_bubbles += 1
                base = float(np.median(scores))
                adj = [max(0.0, s - base) for s in scores]
                sel, unc = self._danh_gia_cum_o(adj, nguong=self.fill_threshold * 0.7)
                marked_bubbles += len(sel)
                uncertain_items += int(unc)
                self._ve_ket_qua_cum(vis, centers, r, sel, unc)
                if len(sel) == 1:
                    digits.append(str(sel[0]))
                elif len(sel) > 1:
                    digits.append("?")
                    errors.append(f"{nhan} cột {col_i + 1}: tô nhiều hơn 1 chữ số.")
                else:
                    digits.append("_")
            return "".join(digits)
        sbd_str = cot_chu_so(luoi(self.SBD_X, self.SBD_Y, "Số báo danh"), "SBD", "SBD")
        if "_" in sbd_str or "?" in sbd_str:
            errors.append(f"Số báo danh chưa hợp lệ ({sbd_str}).")
        mdt_str = cot_chu_so(luoi(self.MDT_X, self.SBD_Y, "Mã đề"), "MDT", "Mã đề")
        if "_" in mdt_str or "?" in mdt_str:
            errors.append(f"Mã đề thi chưa hợp lệ ({mdt_str}).")
        fc_res = {}
        for blk in range(4):
            g = luoi(self.P1_X[blk], self.P1_Y, f"Phần I khối {blk + 1}")
            for row_i in range(10):
                q_num = blk * 10 + row_i + 1
                centers, scores = [], []
                for col_i in range(4):
                    c, sc = cham(*g[row_i, col_i])
                    centers.append(c)
                    scores.append(sc)
                    total_bubbles += 1
                sel, unc = self._danh_gia_cum_o(scores)
                marked_bubbles += len(sel)
                uncertain_items += int(unc)
                if len(sel) > 1:
                    errors.append(f"Phần I - Câu {q_num}: tô nhiều đáp án.")
                self._ve_ket_qua_cum(vis, centers, r, sel, unc)
                fc_res[str(q_num)] = sel
        tf_res = {}
        for blk in range(4):
            for sub_q in range(2):
                q_num = blk * 2 + sub_q + 1
                g = luoi(self.P2_X[blk][sub_q], self.P2_Y, f"Phần II câu {q_num}")
                for sub_idx in range(4):
                    tf_id = (q_num - 1) * 4 + sub_idx + 1
                    centers, scores = [], []
                    for col_i in range(2):
                        c, sc = cham(*g[sub_idx, col_i])
                        centers.append(c)
                        scores.append(sc)
                        total_bubbles += 1
                    sel, unc = self._danh_gia_cum_o(scores)
                    marked_bubbles += len(sel)
                    uncertain_items += int(unc)
                    if len(sel) > 1:
                        errors.append(f"Phần II - Câu {q_num} ý {'abcd'[sub_idx]}: tô cả Đúng và Sai.")
                    self._ve_ket_qua_cum(vis, centers, r, sel, unc)
                    tf_res[str(tf_id)] = sel
        dg_res = {}
        tokens = ["-", ","] + [str(d) for d in range(10)]
        for q_idx in range(6):
            xs = self.P3_X[q_idx]
            nominal, index = [], []
            for col_i in range(4):
                for r_i, tok in enumerate(tokens):
                    if tok == "-" and col_i != 0:
                        continue
                    if tok == "," and col_i not in (1, 2):
                        continue
                    nominal.append((xs[col_i], self.P3_Y[r_i]))
                    index.append((col_i, r_i))
            loc, ok = self._can_khoi(circles, nominal)
            if not ok:
                khoi_loi.append(f"Phần III câu {q_idx + 1}")
            pos = {k: loc[i] for i, k in enumerate(index)}
            chars = []
            cot_ve = []
            for col_i in range(4):
                rows = [r_i for (c_i, r_i) in index if c_i == col_i]
                centers, scores = [], []
                for r_i in rows:
                    c, sc = cham(*pos[(col_i, r_i)])
                    centers.append(c)
                    scores.append(sc)
                    total_bubbles += 1
                sel, unc = self._danh_gia_cum_o(scores)
                marked_bubbles += len(sel)
                uncertain_items += int(unc)
                cot_ve.append((centers, sel, unc))
                if len(sel) == 1:
                    chars.append(tokens[rows[sel[0]]])
                elif len(sel) > 1:
                    chars.append("?")
                    errors.append(f"Phần III - Câu {q_idx + 1} cột {col_i + 1}: tô nhiều ký tự.")
                else:
                    chars.append(None)
            # Một cột tô 2 ô làm cả câu không hợp lệ -> khoanh đỏ mọi ô đã tô trong câu
            cau_loi = any(len(sel) > 1 for _, sel, _ in cot_ve)
            for centers, sel, unc in cot_ve:
                self._ve_ket_qua_cum(vis, centers, r, sel, unc, loi=cau_loi)
            while chars and chars[-1] is None:   
                chars.pop()
            if any(c is None for c in chars):       
                errors.append(f"Phần III - Câu {q_idx + 1}: có cột bỏ trống xen giữa các ký tự.")
                chars = ["_" if c is None else c for c in chars]
            dg_res[str(q_idx + 1)] = "".join(chars)
        if self._so_o_bi_cat:
            errors.append(f"Ảnh bị cắt mất {self._so_o_bi_cat} ô tròn: hãy quét/chụp lại đủ cả phiếu.")
        if khoi_loi:
            warnings.append("Không bám được lưới ở: " + ", ".join(khoi_loi) + " (dùng toạ độ chuẩn).")
        if circles is None or len(circles) < 400:
            warnings.append(
                f"Chỉ dò được {0 if circles is None else len(circles)} ô tròn (mong đợi ~570); ảnh có thể mờ hoặc lệch."
            )
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        out_img_path = os.path.join(output_dir, f"{base_name}_ket_qua.jpg")
        cv2.imwrite(out_img_path, vis)
        total_items = 6 + 3 + 40 + 32 + 24
        reliable_rate = max(0.0, min(1.0, (total_items - uncertain_items) / float(total_items)))
        record = {
            "org": os.path.basename(image_path),
            "out": out_img_path,
            "sbd": sbd_str,
            "mdt": mdt_str,
            "res": {"fc": fc_res, "tf": tf_res, "dg": dg_res},
            "stats": {
                "total_bubbles": total_bubbles,
                "marked_bubbles": marked_bubbles,
                "uncertain_items": uncertain_items,
                "reliable_rate": round(reliable_rate, 4),
            },
            "err": errors,
            "warn": "; ".join(warnings),
        }
        debug_imgs = {"gray": gray, "enhanced": enhanced, "binary": binary}
        return record, debug_imgs