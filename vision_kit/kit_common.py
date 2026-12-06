# Helper kecil yang dipakai bersama oleh semua skrip di vision_kit
from pathlib import Path
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def load_cfg(path="classes.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def class_names(cfg):
    return [c["name"] for c in cfg["classes"]]


def list_images(root):
    root = Path(root).expanduser()
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)


def write_classes_txt(folder, names):
    # LabelImg (mode YOLO) baca daftar kelas dari classes.txt di folder label
    Path(folder, "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")


def reviewed_rel(raw):
    """Jalur relatif (sesi/cam/file) semua gambar yang SUDAH ada di raw/<ronde>/..., supaya tidak diambil lagi dari pool."""
    raw = Path(raw).expanduser()
    if not raw.exists(): return set()
    return {Path(*p.relative_to(raw).parts[1:]) for p in list_images(raw) if len(p.relative_to(raw).parts) > 1}
