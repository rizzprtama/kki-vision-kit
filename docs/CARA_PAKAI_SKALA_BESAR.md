# Skala besar (pool ~20k frame): seleksi -> review terarah -> latih
Tambahan di atas CARA_PAKAI_VISION.md. Kelas sekarang urut C++: 0 hijau, 1 merah, 2 sbox, 3 ubox.
Warna sbox/ubox di classes.yaml masih PLACEHOLDER; ubox terendam jadi HSV kurang andal.

## Alur
```
1_record.py --out ~/kki_data/pool --tag latihan_pagi ...      # rekaman penuh, JANGAN diedit/dilabel

# 0) BIBIT: 200 gambar paling beragam, SEMUA 4 kelas dilabel tangan (LabelImg; bagi ke beberapa orang)
7_select_diverse.py --raw ~/kki_data/pool --out ~/kki_data/raw/seed --total 200
9_node_view.py --src ~/kki_data/raw --dst ~/kki_data/raw_node
4_split.py --raw ~/kki_data/raw_node --out ~/kki_data/dataset
5_train_export.py --data ~/kki_data/dataset/data.yaml --name latihan_v0

# tiap ronde (v0 -> v1 -> ...): model memburu frame sulit di pool
10_review_queue.py --weights runs/latihan_v0/weights/best.pt --images ~/kki_data/pool \
    --out ~/kki_data/raw/ronde1 --qa-out ~/kki_data/qa1 --budget 1500
   koreksi raw/ronde1 di LabelImg (label prediksi sudah ada, tinggal diperbaiki)
   cakupan tambahan (opsional): 7_select_diverse.py ... --out ~/kki_data/raw/div1 --total 1500
     lalu 6_autolabel_model.py --weights ... --images ~/kki_data/raw/div1 dan koreksi semuanya
   nilai qa1/qa_list.txt: tulis qa_result.txt "path,ok" / "path,salah" -> 10_review_queue.py --report qa_result.txt
   lalu 9 -> 4 -> 5 lagi (--weights best.pt sebelumnya --lr0 0.001 --name latihan_v1)

# lokasi lomba: rekam --tag lomba_..., ulangi satu ronde di atas, lalu SETELAH 4_split:
11_oversample.py --dataset ~/kki_data/dataset --prefix lomba --times 3
5_train_export.py ... --weights runs/latihan_vX/weights/best.pt --lr0 0.001 --epochs 50
```
Aturan: 4_split hanya dijalankan di folder berisi label terverifikasi (raw_node), bukan di pool.
10 menulis label prediksi hanya untuk gambar antrean/QA; pool tidak pernah dilabeli massal.
Kenapa bibit tangan semua kelas: label HSV tetap harus diperiksa satu-satu (verified-only), jadi
hematnya kecil, dan ubox terendam paling tidak cocok untuk HSV. (3_autolabel_hsv.py tetap boleh dipakai
sebagai pra-label di folder seed kalau warnanya sudah terkalibrasi; tidak wajib.)

## Terukur (sandbox 1 inti, data sintetis)
7_select ~3 ms/gambar (20k ~ 1-2 menit; k-means 10k frame k=1500: 4 dtk). 9_node_view ~4 ms/gambar.
Inferensi 10_review_queue dan training BELUM terukur: ukur di dry-run.

## BELUM teruji
- Training + export asli di 5_train_export.py (hanya patch ir_version dan cek output (1,8,5040) yang dites, pakai ONNX mini).
- 10_review_queue.py dengan model sungguhan (dites dengan ultralytics tiruan).
- Seleksi pada gambar air/silau sungguhan: sintetis cuma membuktikan tiap 'adegan' terwakili.
