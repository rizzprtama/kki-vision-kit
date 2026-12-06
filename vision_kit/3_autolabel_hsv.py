#!/usr/bin/env python3
"""Auto-label objek berwarna solid pakai HSV -> file .txt format YOLO (di samping gambar,
siap dibuka LabelImg). Label yang SUDAH ADA tidak ditimpa (supaya hasil koreksi aman).
Gambar mencurigakan (0 deteksi / terlalu banyak) dicatat di review_list.txt.

  python3 3_autolabel_hsv.py --images ~/kki_data/raw --preview
"""
import argparse
from pathlib import Path
import cv2, numpy as np
from kit_common import load_cfg, class_names, list_images, write_classes_txt


def detect(img, cfg):
    p = cfg["params"]
    h, w = img.shape[:2]
    k = int(p.get("blur", 5)) | 1
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (k, k), 0), cv2.COLOR_BGR2HSV)
    top = int(h * p.get("ignore_top", 0.0))
    out = []
    for cid, c in enumerate(cfg["classes"]):
        mask = np.zeros((h, w), np.uint8)
        for lo, hi in c["ranges"]:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask[:top] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < p["min_area"]: continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if max(bw / bh, bh / bw) > p["max_aspect"]: continue
            hull = cv2.contourArea(cv2.convexHull(cnt))
            if hull > 0 and area / hull < p["min_solidity"]: continue
            out.append((cid, x, y, bw, bh))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--classes", default="classes.yaml")
    ap.add_argument("--overwrite", action="store_true", help="timpa label yang sudah ada (HATI-HATI)")
    ap.add_argument("--preview", action="store_true", help="simpan gambar berkotak ke folder preview/")
    a = ap.parse_args()

    cfg = load_cfg(a.classes)
    names = class_names(cfg)
    root = Path(a.images).expanduser()
    imgs = list_images(root)
    review, counts, done, skipped = [], [0] * len(names), 0, 0
    prev_dir = root / "preview"
    for p in imgs:
        if "preview" in p.parts: continue
        lbl = p.with_suffix(".txt")
        if lbl.exists() and not a.overwrite:
            skipped += 1; continue
        img = cv2.imread(str(p))
        if img is None: continue
        H, W = img.shape[:2]
        dets = detect(img, cfg)
        lbl.write_text("".join(f"{c} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}\n"
                               for c, x, y, w, h in dets))
        write_classes_txt(p.parent, names)
        per = [0] * len(names)
        for c, *_ in dets: per[c] += 1; counts[c] += 1
        if not dets or max(per) > cfg["params"]["max_per_class"]:
            review.append(str(p))
        if a.preview:
            for c, x, y, w, h in dets:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
                cv2.putText(img, names[c], (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            prev_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(prev_dir / f"{p.parent.parent.name}_{p.parent.name}_{p.name}"), img)
        done += 1
    (root / "review_list.txt").write_text("\n".join(review) + ("\n" if review else ""))
    print(f"Dilabel: {done} gambar (dilewati karena sudah ada label: {skipped})")
    print("Jumlah kotak per kelas:", dict(zip(names, counts)))
    print(f"Perlu dicek manual: {len(review)} gambar -> {root/'review_list.txt'}")


if __name__ == "__main__":
    main()
