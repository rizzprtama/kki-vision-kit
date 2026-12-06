# Auto-label v2: kenapa dulu ngawur, dan cara pakai yang baru

## Kenapa auto-label lama hasilnya acak-acakan
Dari kode, ada 5 penyebab. Beberapa saling menumpuk.

1. **Model v0 cuma belajar dari 200 gambar.** Dia pelabel yang lemah. Skrip lama menulis semua tebakan dengan skor >= 0.30, jadi tebakan asal ikut tertulis sebagai "label".
2. **Satu ambang untuk semua kelas.** Ubox (terendam) dan sbox biasanya jauh lebih sulit daripada hijau/merah, jadi ambang 0.30 yang sama membuat kelas sulit paling berantakan.
3. **Gambar yang dilihat model beda dengan saat latihan.** Latihan memakai `raw_node` (diperkecil 432x240 lalu dibesarkan lagi), tapi auto-label membaca gambar asli.
4. **Satu objek bisa dapat dua label.** NMS bawaan YOLO per kelas, jadi kotak yang sama bisa jadi "hijau" dan "merah" sekaligus.
5. **Label tebakan bisa bocor ke training.** `4_split.py` memakai semua gambar yang punya `.txt`, termasuk yang belum kamu periksa. Ini melanggar Aturan Emas #1 di panduanmu.

Kalau yang kamu jalankan `3_autolabel_hsv.py`: rentang HSV `sbox` (kuning) dan `ubox` (biru) di `classes.yaml` masih PLACEHOLDER, dan ubox terendam warnanya bergeser. Jangan pakai HSV untuk dua kelas itu.

## Yang berubah
| File | Perubahan |
|---|---|
| `6_autolabel_model.py` | Ditulis ulang: node-view, NMS lintas-kelas, ambang per kelas, buang kotak kecil/pipih, cek warna HSV (hanya hijau/merah), montase untuk review cepat, penanda `UNREVIEWED`, mode `--approve` |
| `12_kalibrasi_autolabel.py` | BARU: mengukur akurasi model terhadap label tanganmu, membuat `autolabel_thresholds.json`, `--audit` mencari label tanganmu yang kemungkinan salah |
| `autolabel_lib.py` | BARU: fungsi bantu (sudah dites dengan data sintetis) |
| `9_node_view.py` | Menolak menyalin folder yang masih `UNREVIEWED` |
| `classes.yaml` | `color_check: true` untuk hijau dan merah |

Tidak ada skrip lain yang berubah. Perintah lama `6_autolabel_model.py --weights ... --images ...` tetap jalan.

## Cara pakai (urut)

### 1. Latih v0 seperti biasa (Bagian 2.5 panduan)
Saran: untuk bibit 200 gambar, pakai `4_split.py ... --block 5`, bukan bawaan 30. Dengan blok 30, val cuma 1-2 blok dan bisa tidak memuat ubox, jadi mAP dan ambang tidak bisa dipercaya.

### 2. Kalibrasi: seberapa jauh model boleh dipercaya?
```
cd ~/KKI_PROYEK/vision_kit
python3 12_kalibrasi_autolabel.py --weights runs/latihan_v0/weights/best.pt \
    --data ~/KKI_PROYEK/kki_data/dataset
```
Hasilnya tabel per kelas (precision, recall, ambang) dan file `autolabel_thresholds.json`. Baca kolom catatan:
- "HANYA N label tangan" berarti kelas itu terlalu sedikit di val. Ambangnya dikunci 0.90, jadi semua tebakan kelas itu wajib dicek.
- Bagian "Tertukar kelas" menunjukkan kelas mana yang sering dikira kelas lain.

### 3. (Sangat disarankan) Audit label tanganmu
```
python3 12_kalibrasi_autolabel.py --weights runs/latihan_v0/weights/best.pt \
    --data ~/KKI_PROYEK/kki_data/dataset --audit --raw-node ~/KKI_PROYEK/kki_data/raw_node
```
Lihat `audit_label.txt` dan `audit_preview/` (kotak PUTIH = label tanganmu, berwarna = tebakan model). Kalau 200 label bibit ada yang keliru atau tidak konsisten, semua ronde berikutnya ikut rusak. Perbaiki yang memang salah di LabelImg, lalu ulangi langkah 1.

### 4. Auto-label (folder kecil yang akan kamu periksa semua, seperti div1)
```
python3 6_autolabel_model.py --weights runs/latihan_v0/weights/best.pt \
    --images ~/KKI_PROYEK/kki_data/raw/div1
```
Tambahkan `--tta` kalau mau lebih akurat (2-3x lebih lambat). Tetap JANGAN diarahkan ke `pool`.

### 5. Periksa lewat montase, bukan LabelImg satu-satu
Buka `raw/div1/preview/`. Urutan: `cek_*` (paling mencurigakan dulu), `kosong_*`, lalu `yakin_*`. Satu gambar montase berisi 9 foto bernomor #1-#9. Kotak yang ditandai `!` sedang meragukan. Kotak merah berlabel "hijau" mudah ketahuan.

Tulis yang SALAH di `tandai.txt`:
```
cek_001 3 7        # montase cek_001, foto nomor 3 dan 7 salah
yakin_014 2
```
Yang `yakin_*` tetap harus di-skim. Model bisa salah tapi yakin, dan itu tidak ketahuan lewat skor.

### 6. Setujui
```
python3 6_autolabel_model.py --approve ~/KKI_PROYEK/kki_data/raw/div1 --salah tandai.txt
```
Foto yang ditandai salah dipindah ke `div1_perbaiki` (label tebakan ikut). Koreksi di LabelImg, lalu `--approve` folder itu juga. Sisanya disetujui, dan baru sesudah itu `9_node_view.py` mau menyalinnya ke training.

## Batas yang jujur
- Perbaikan ini dites dengan **data sintetis dan ultralytics tiruan**, bukan dengan gambar atau bobot YOLO asli. Logika penyaringan, montase, approve, kalibrasi, dan audit terbukti jalan. Kualitas hasil di gambar air/silau aslimu belum terbukti.
- Auto-label tidak bisa lebih pintar dari model v0. Kalau kelas tertentu memang lemah (biasanya ubox), jalur yang benar tetap koreksi manual, dan skrip ini membuatnya jauh lebih cepat.
- Ambang dari 12_kalibrasi dihitung dari val kecil, jadi kasar. Makin banyak data berlabel, ulangi kalibrasi.
- Cek warna HSV hanya untuk hijau dan merah, dan hanya andal kalau HSV sudah dikalibrasi (`2_calibrate_hsv.py`).
