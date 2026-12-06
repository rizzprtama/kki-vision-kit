#!/usr/bin/env python3
"""Pilih subset gambar yang paling beragam dari rekaman besar (tanpa bobot model, tanpa internet).
Fitur per gambar: histogram HSV + thumbnail abu-abu 16x9 (+ posisi objek 4x3 kalau label .txt ada).
K-means per folder (= per sesi & kamera), ambil gambar paling dekat pusat tiap klaster.
Hasil disalin (gambar + .txt kalau ada) ke --out dengan struktur folder yang sama.

  python3 7_select_diverse.py --raw ~/kki_data/pool --out ~/kki_data/raw --total 3000
"""
import argparse, shutil
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from kit_common import list_images, reviewed_rel


def feature(p):
    img = cv2.imread(str(p))
    if img is None: return None
    s = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
    h, sa, v = cv2.split(cv2.cvtColor(s, cv2.COLOR_BGR2HSV))
    col = (sa >= 50) & (v >= 40)   # hue piksel abu-abu/silau itu acak -> hanya piksel berwarna yang dihitung
    hist = np.concatenate([np.histogram(h[col], 12, (0, 180))[0], np.histogram(v, 6, (0, 256))[0]]).astype(np.float32)
    thumb = cv2.resize(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (16, 9), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0
    pos = np.zeros(12, np.float32)   # peta posisi objek 4x3 dari label (kalau ada)
    lbl = p.with_suffix(".txt")
    if lbl.exists():
        for ln in lbl.read_text().split("\n"):
            v = ln.split()
            if len(v) >= 3: pos[min(int(float(v[2]) * 3), 2) * 4 + min(int(float(v[1]) * 4), 3)] = 1
    unit = lambda x: x / (np.linalg.norm(x) + 1e-6)
    # thumb sengaja tidak dinormalisasi: kecerahan/silau ikut menentukan, noise tidak diperbesar
    return np.concatenate([unit(np.sqrt(hist / (hist.sum() + 1e-6))), thumb / 12.0, 0.3 * pos]).astype(np.float32)


def pick(feats, k, seed):
    """index k anggota paling dekat pusat klaster (k-means)."""
    n = len(feats)
    if k >= n: return list(range(n))
    cv2.setRNGSeed(seed)
    _, lab, cen = cv2.kmeans(feats, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1e-3), 1, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel(); out = []
    for c in range(k):
        idx = np.where(lab == c)[0]
        if len(idx): out.append(int(idx[np.argmin(((feats[idx] - cen[c]) ** 2).sum(1))]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total", type=int, default=3000, help="jumlah gambar yang dipilih (dibagi proporsional per folder)")
    ap.add_argument("--exclude", default="~/kki_data/raw", help="lewati gambar yang sudah ada di folder raw ini (hindari ambil ulang)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    raw, out = Path(a.raw).expanduser(), Path(a.out).expanduser()
    done = reviewed_rel(a.exclude)
    groups, skipped = defaultdict(list), 0
    for p in list_images(raw):
        if "preview" in p.parts: continue
        if p.relative_to(raw) in done: skipped += 1; continue
        groups[p.parent].append(p)
    if skipped: print(f"Dilewati (sudah ada di {a.exclude}): {skipped}")
    N = sum(len(v) for v in groups.values())
    if N == 0: raise SystemExit("Tidak ada gambar.")
    chosen = 0
    for folder, ps in sorted(groups.items()):
        fs = [(p, feature(p)) for p in ps]
        fs = [(p, f) for p, f in fs if f is not None]
        k = max(1, round(a.total * len(fs) / N))
        for i in pick(np.stack([f for _, f in fs]), k, a.seed):
            p = fs[i][0]; dst = out / p.relative_to(raw)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, dst); chosen += 1
            if p.with_suffix(".txt").exists(): shutil.copy(p.with_suffix(".txt"), dst.with_suffix(".txt"))
            if (folder / "classes.txt").exists(): shutil.copy(folder / "classes.txt", dst.parent / "classes.txt")
        print(f"{folder.relative_to(raw)}: {len(fs)} -> {k}")
    print(f"Terpilih {chosen} dari {N} gambar -> {out}")


if __name__ == "__main__":
    main()
