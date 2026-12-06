#!/usr/bin/env python3
"""Fungsi bantu untuk auto-label v2 (dipakai 6_autolabel_model.py dan 12_kalibrasi_autolabel.py).
Semua fungsi di sini 'murni' (tanpa ultralytics), jadi bisa dites tanpa GPU.

Format deteksi : (cls, conf, cx, cy, w, h)   koordinat ternormalisasi 0..1
Format label GT: (cls, cx, cy, w, h)
"""
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

UNREVIEWED = "UNREVIEWED"   # file penanda: folder ini berisi label tebakan yang BELUM diperiksa manusia
# BGR, urutan = ID kelas (hijau, merah, sbox, ubox); kelas ke-5 dst. dapat warna putar ulang
CLASS_COLORS = [(0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 120, 0)]


def to_node_view(img, size=(640, 360), pre=(432, 240)):
    """Sama persis dengan 9_node_view.py: gambar dilihat seperti yang dilihat model di kapal."""
    img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    img = cv2.resize(img, pre, interpolation=cv2.INTER_LINEAR)
    return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)


def iou(a, b):
    """a, b = (cx, cy, w, h)."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def shape_ok(box, W, H, min_area_frac, max_aspect):
    """Buang kotak yang terlalu kecil atau terlalu pipih (hampir pasti sampah/pantulan)."""
    _, _, w, h = box
    if w * h < min_area_frac or w <= 0 or h <= 0:
        return False
    pw, ph = w * W, h * H
    return max(pw / ph, ph / pw) <= max_aspect


def color_fractions(hsv, box, cfg, ids):
    """Porsi piksel di 60% tengah kotak yang masuk rentang HSV tiap kelas di `ids`."""
    H, W = hsv.shape[:2]
    cx, cy, w, h = box
    x1, x2 = max(int((cx - 0.3 * w) * W), 0), min(int((cx + 0.3 * w) * W) + 1, W)
    y1, y2 = max(int((cy - 0.3 * h) * H), 0), min(int((cy + 0.3 * h) * H) + 1, H)
    if x2 <= x1 or y2 <= y1:
        return {i: 0.0 for i in ids}
    crop = hsv[y1:y2, x1:x2]
    out = {}
    for cid in ids:
        m = np.zeros(crop.shape[:2], np.uint8)
        for lo, hi in cfg["classes"][cid]["ranges"]:
            m |= cv2.inRange(crop, np.array(lo, np.uint8), np.array(hi, np.uint8))
        out[cid] = float(m.mean() / 255.0)
    return out


def load_thresholds(path, default=0.60):
    """JSON {"hijau": 0.55, ..., "_default": 0.6}. Kelas yang tidak ada -> _default."""
    thr = {"_default": default}
    if path and Path(path).expanduser().exists():
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        thr.update({k: float(v) for k, v in data.items() if isinstance(v, (int, float))})
    return thr


def triage(dets, img, cfg, thr, lo=0.25, min_area_frac=0.0002, max_aspect=6.0,
           color_min=0.10, overlap_iou=0.30):
    """Saring deteksi mentah satu gambar.
    Return (kept, status, flags):
      kept   = [{"cls","conf","box":(cx,cy,w,h),"notes":[...]}]
      status = "yakin" (semua kotak lolos)  |  "cek" (ada yang meragukan)  |  "kosong" (tidak ada kotak)
    Aturan:
      - skor < lo, bentuk aneh                       -> kotak DIBUANG
      - skor < ambang kelas                          -> kotak dipertahankan tapi gambar = "cek" (tanda 'ragu')
      - kelas ber-color_check dan warnanya tidak cocok:
            skor < ambang -> DIBUANG;  skor tinggi -> dipertahankan, gambar = "cek" (tanda 'warna_beda')
      - dua kotak beda kelas saling tumpang tindih    -> "cek"
      - terlalu banyak kotak satu kelas               -> "cek"
    """
    names = [c["name"] for c in cfg["classes"]]
    check = [i for i, c in enumerate(cfg["classes"]) if c.get("color_check")]
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if check else None
    kept, flags = [], set()
    for cls, conf, cx, cy, w, h in sorted(dets, key=lambda d: -d[1]):
        if conf < lo or cls >= len(names):
            continue
        box = (cx, cy, w, h)
        if not shape_ok(box, W, H, min_area_frac, max_aspect):
            continue
        t = thr.get(names[cls], thr["_default"])
        notes = []
        if cls in check:
            fr = color_fractions(hsv, box, cfg, check)
            if fr[cls] < color_min:
                if conf < t:
                    continue
                mirip = [c for c in check if c != cls and fr[c] >= 0.4]
                notes.append("warna_beda" + (f"(mirip {names[mirip[0]]})" if mirip else ""))
        if conf < t:
            notes.append("ragu")
        kept.append({"cls": cls, "conf": conf, "box": box, "notes": notes})
        flags.update(n.split("(")[0] for n in notes)
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if kept[i]["cls"] != kept[j]["cls"] and iou(kept[i]["box"], kept[j]["box"]) > overlap_iou:
                flags.add("tumpang_tindih")
    per = Counter(k["cls"] for k in kept)
    if per and max(per.values()) > cfg.get("params", {}).get("max_per_class", 6):
        flags.add("terlalu_banyak")
    status = "kosong" if not kept else ("cek" if flags else "yakin")
    return kept, status, flags


def match_dets(gt, preds, iou_thr=0.5):
    """Cocokkan prediksi ke label manual (greedy dari skor tertinggi, harus kelas sama).
    Return ({idx_pred: (tp, idx_gt|None, kelas_gt_yang_tertukar|None)}, [idx_gt yang tidak ditemukan])."""
    used, res = set(), {}
    for i in sorted(range(len(preds)), key=lambda k: -preds[k][1]):
        c, _, *b = preds[i]
        best, bj = iou_thr, None
        for j, g in enumerate(gt):
            if j in used or g[0] != c:
                continue
            v = iou(b, g[1:])
            if v >= best:
                best, bj = v, j
        if bj is not None:
            used.add(bj)
            res[i] = (True, bj, None)
            continue
        tertukar, bv = None, iou_thr
        for g in gt:
            if g[0] != c:
                v = iou(b, g[1:])
                if v >= bv:
                    bv, tertukar = v, g[0]
        res[i] = (False, None, tertukar)
    return res, [j for j in range(len(gt)) if j not in used]


def draw_tile(img, kept, names, num, label, status, size=(480, 270), gt=None):
    """Satu kotak montase: gambar + kotak prediksi (warna per kelas) + nomor + nama file.
    kept boleh berisi dict triage atau tuple deteksi. gt (opsional) digambar putih."""
    tile = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    sx, sy = size

    def txt(s, org, color, scale=0.5):
        cv2.putText(tile, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(tile, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    for g in gt or []:
        c, cx, cy, w, h = g
        cv2.rectangle(tile, (int((cx - w / 2) * sx), int((cy - h / 2) * sy)),
                      (int((cx + w / 2) * sx), int((cy + h / 2) * sy)), (255, 255, 255), 1)
    for k in kept:
        if isinstance(k, dict):
            c, conf, (cx, cy, w, h), bad = k["cls"], k["conf"], k["box"], bool(k["notes"])
        else:
            c, conf, cx, cy, w, h = k
            bad = False
        col = CLASS_COLORS[c % len(CLASS_COLORS)]
        p1 = (int((cx - w / 2) * sx), int((cy - h / 2) * sy))
        cv2.rectangle(tile, p1, (int((cx + w / 2) * sx), int((cy + h / 2) * sy)), col, 2)
        txt(f"{names[c]} {conf:.2f}{' !' if bad else ''}", (p1[0], max(p1[1] - 4, 12)), col, 0.45)
    border = {"yakin": (0, 200, 0), "cek": (0, 140, 255), "kosong": (160, 160, 160)}.get(status, (255, 255, 255))
    cv2.rectangle(tile, (0, 0), (sx - 1, sy - 1), border, 3)
    txt(f"#{num}", (8, 24), (255, 255, 255), 0.8)
    txt(label[-44:], (8, sy - 8), (255, 255, 255), 0.42)
    return tile


def make_montages(tiles, cols=3, rows=3, size=(480, 270)):
    """Daftar tile -> daftar gambar montase (cols x rows per gambar)."""
    per, out = cols * rows, []
    for s in range(0, len(tiles), per):
        chunk = list(tiles[s:s + per])
        n_rows = -(-len(chunk) // cols)   # baris yang benar-benar terpakai (tanpa area hitam kosong)
        chunk += [np.zeros((size[1], size[0], 3), np.uint8)] * (n_rows * cols - len(chunk))
        out.append(np.vstack([np.hstack(chunk[r * cols:(r + 1) * cols]) for r in range(n_rows)]))
    return out
