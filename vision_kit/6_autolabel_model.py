#!/usr/bin/env python3
"""Auto-label v2: model menebak label, tebakan DISARING, lalu dibuat montase supaya
pemeriksaan manusia cepat (lihat 9 gambar sekaligus, bukan buka satu-satu di LabelImg).

Beda dengan versi lama:
  - gambar dilihat seperti di kapal (node-view), sama dengan data latih
  - ambang skor per kelas (dari 12_kalibrasi_autolabel.py), bukan satu angka 0.30 untuk semua
  - NMS lintas-kelas: satu objek tidak bisa berlabel ganda (mis. hijau DAN merah)
  - kotak terlalu kecil/pipih dibuang; kelas berwarna solid dicek ulang dengan HSV
  - folder diberi penanda UNREVIEWED: 9_node_view.py menolak menyalinnya ke training
    sampai kamu menyetujuinya (--approve). Label tebakan tidak bisa bocor ke training.
  - label yang sudah ada TIDAK ditimpa (label tangan 200 gambar aman)

LANGKAH:
  1) tebak:    python3 6_autolabel_model.py --weights runs/latihan_v0/weights/best.pt \\
                   --images ~/KKI_PROYEK/kki_data/raw/div1
  2) lihat montase di <folder>/preview/ (cek_001.jpg dst. dulu, lalu kosong_*, lalu yakin_*)
  3) tulis nomor yang SALAH di file tandai.txt, contoh isinya:
         cek_001 2 5          <- montase cek_001, kotak nomor 2 dan 5 salah
         yakin_014 7
  4) setujui:  python3 6_autolabel_model.py --approve ~/KKI_PROYEK/kki_data/raw/div1 --salah tandai.txt
     Yang ditandai salah dipindah ke div1_perbaiki (label tebakan ikut, tinggal dikoreksi di LabelImg,
     lalu --approve folder itu juga). Sisanya disetujui dan boleh masuk training.
"""
import argparse, csv, shutil
from pathlib import Path
import cv2
from kit_common import load_cfg, class_names, list_images, write_classes_txt
from autolabel_lib import (UNREVIEWED, to_node_view, load_thresholds, triage, draw_tile, make_montages)

STATUS_ORDER = ("cek", "kosong", "yakin")


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def approve(folder, salah_file):
    root = Path(folder).expanduser()
    marker = root / UNREVIEWED
    if not marker.exists():
        print(f"{root} tidak punya penanda {UNREVIEWED} (sudah disetujui, atau bukan hasil auto-label)."); return
    moved = []
    if salah_file:
        for line in Path(salah_file).expanduser().read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if not line: continue
            if Path(line).expanduser().exists():
                moved.append(Path(line).expanduser()); continue
            tok = line.split()
            mapping = root / "preview" / f"{tok[0]}.txt"
            if not mapping.exists():
                print(f"LEWATI (montase tidak ditemukan): {line}"); continue
            tiles = dict(l.split("\t", 1) for l in mapping.read_text(encoding="utf-8").splitlines() if "\t" in l)
            for n in tok[1:]:
                n = n.lstrip("#")
                if n in tiles: moved.append(Path(tiles[n]))
                else: print(f"LEWATI (nomor {n} tidak ada di {tok[0]})")
    if moved:
        fix = root.parent / f"{root.name}_perbaiki"
        names = None
        for p in dict.fromkeys(moved):
            if not p.exists(): continue
            dst = fix / p.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dst)
            if p.with_suffix(".txt").exists(): shutil.move(str(p.with_suffix(".txt")), dst.with_suffix(".txt"))
            if (p.parent / "classes.txt").exists():
                shutil.copy(p.parent / "classes.txt", dst.parent / "classes.txt")
        (fix / UNREVIEWED).write_text("Koreksi semua gambar di sini di LabelImg, lalu jalankan --approve pada folder ini.\n", encoding="utf-8")
        print(f"{len(set(moved))} gambar ditandai salah -> dipindah ke {fix}")
        print(f"  koreksi di LabelImg, lalu: python3 6_autolabel_model.py --approve {fix}")
    marker.unlink()
    print(f"DISETUJUI: {root} (gambar yang tersisa boleh masuk training lewat 9_node_view.py).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights"); ap.add_argument("--images")
    ap.add_argument("--classes", default="classes.yaml")
    ap.add_argument("--thresholds", default="autolabel_thresholds.json",
                    help="ambang per kelas dari 12_kalibrasi_autolabel.py (kalau file tidak ada -> pakai --conf-hi)")
    ap.add_argument("--conf-hi", type=float, default=0.60, help="ambang 'yakin' kalau belum ada hasil kalibrasi")
    ap.add_argument("--conf-lo", type=float, default=0.25, help="kotak di bawah skor ini dibuang")
    ap.add_argument("--iou", type=float, default=0.50, help="NMS lintas-kelas")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tta", action="store_true", help="test-time augmentation: lebih akurat, ~2-3x lebih lambat")
    ap.add_argument("--no-node-view", action="store_true", help="matikan simulasi pandangan kapal (tidak disarankan)")
    ap.add_argument("--min-area", type=float, default=0.0002, help="luas kotak minimum (porsi dari gambar)")
    ap.add_argument("--max-aspect", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--overwrite", action="store_true", help="timpa label yang ada (yang lama disimpan sebagai .txt.bak)")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--approve", metavar="FOLDER", help="setujui folder yang sudah diperiksa")
    ap.add_argument("--salah", metavar="FILE", help="dipakai bersama --approve: daftar gambar/nomor tile yang salah")
    a = ap.parse_args()

    if a.approve: return approve(a.approve, a.salah)
    if not (a.weights and a.images): ap.error("butuh --weights dan --images (atau --approve FOLDER)")

    cfg = load_cfg(a.classes); names = class_names(cfg)
    thr = load_thresholds(a.thresholds, a.conf_hi)
    print("Ambang 'yakin':", {n: thr.get(n, thr["_default"]) for n in names},
          "(dari kalibrasi)" if Path(a.thresholds).expanduser().exists() else "(BELUM dikalibrasi -> pakai --conf-hi; jalankan 12_kalibrasi_autolabel.py)")
    root = Path(a.images).expanduser()
    todo = [p for p in list_images(root) if "preview" not in p.parts
            and (a.overwrite or not p.with_suffix(".txt").exists())]
    if not todo:
        print("Semua gambar sudah punya label (pakai --overwrite kalau mau menimpa)."); return

    from ultralytics import YOLO
    model = YOLO(a.weights)
    if len(model.names) != len(names):
        raise SystemExit(f"Model punya {len(model.names)} kelas, classes.yaml punya {len(names)}. Urutan/jumlah harus sama.")

    rows, groups = [], {s: [] for s in STATUS_ORDER}
    for batch in chunks(todo, a.batch):
        imgs = [(p, cv2.imread(str(p))) for p in batch]
        imgs = [(p, im) for p, im in imgs if im is not None]
        views = [im if a.no_node_view else to_node_view(im) for _, im in imgs]
        results = model.predict(views, conf=a.conf_lo, iou=a.iou, agnostic_nms=True, imgsz=a.imgsz,
                                augment=a.tta, device=a.device, verbose=False)
        for (p, im), view, r in zip(imgs, views, results):
            b = r.boxes
            dets = [(int(c), float(s), *xywh) for c, s, xywh in zip(b.cls.tolist(), b.conf.tolist(), b.xywhn.tolist())]
            kept, status, flags = triage(dets, im, cfg, thr, lo=a.conf_lo, min_area_frac=a.min_area, max_aspect=a.max_aspect)
            lbl = p.with_suffix(".txt")
            if lbl.exists():
                shutil.copy(lbl, lbl.with_name(lbl.name + ".bak"))
            lbl.write_text("".join(f"{k['cls']} {k['box'][0]:.6f} {k['box'][1]:.6f} {k['box'][2]:.6f} {k['box'][3]:.6f}\n" for k in kept))
            write_classes_txt(p.parent, names)
            minc = min((k["conf"] for k in kept), default=0.0)
            rows.append((str(p), status, len(kept), f"{minc:.3f}", "+".join(sorted(flags))))
            groups[status].append((len(flags), minc, p, im, kept))

    with open(root / "autolabel_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["gambar", "status", "jumlah_kotak", "skor_min", "tanda"]); w.writerows(rows)
    (root / "review_list.txt").write_text("".join(f"{p}\n" for p, s, *_ in rows if s == "cek"), encoding="utf-8")
    (root / UNREVIEWED).write_text("Label di folder ini hasil tebakan model dan BELUM diperiksa. "
                                   "Periksa montase di preview/, lalu: python3 6_autolabel_model.py --approve <folder>\n", encoding="utf-8")

    if not a.no_preview:
        prev = root / "preview"
        if prev.exists(): shutil.rmtree(prev)
        prev.mkdir()
        for s in STATUS_ORDER:
            items = sorted(groups[s], key=lambda g: (-g[0], g[1]))   # paling mencurigakan dulu
            tiles = [draw_tile(im, kept, names, (i % 9) + 1, f"{p.parent.parent.name}/{p.parent.name}/{p.stem}", s)
                     for i, (_, _, p, im, kept) in enumerate(items)]
            for m, (mont, chunk) in enumerate(zip(make_montages(tiles), chunks(items, 9)), 1):
                name = f"{s}_{m:03d}"
                cv2.imwrite(str(prev / f"{name}.jpg"), mont, [cv2.IMWRITE_JPEG_QUALITY, 85])
                (prev / f"{name}.txt").write_text("".join(f"{k}\t{it[2]}\n" for k, it in enumerate(chunk, 1)), encoding="utf-8")

    n = {s: len(groups[s]) for s in STATUS_ORDER}
    per = [0] * len(names)
    for g in groups.values():
        for *_, kept in g:
            for k in kept: per[k["cls"]] += 1
    print(f"Selesai: {len(rows)} gambar | cek: {n['cek']} | kosong: {n['kosong']} | yakin: {n['yakin']}")
    print("Jumlah kotak per kelas:", dict(zip(names, per)))
    print(f"Montase: {root/'preview'}  (mulai dari cek_001.jpg; nomor #1-#9 di tiap gambar)")
    print(f"Folder diberi penanda {UNREVIEWED}: BELUM masuk training. Setelah diperiksa -> --approve {root}")


if __name__ == "__main__":
    main()
