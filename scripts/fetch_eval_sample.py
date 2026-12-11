"""Fetch a compact (~10-15 MB), multi-cuisine + non-food held-out evaluation set into eval_data/."""

from __future__ import annotations

import csv
import io
import logging
import shutil
import tempfile
import time
from pathlib import Path

import httpx
import pyarrow.parquet as pq
from PIL import Image

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval_data"
IMAGES_DIR = EVAL_DIR / "images"
LABELS_CSV = EVAL_DIR / "labels.csv"
ADDITIONAL_FOODS_DIR = (
    REPO_ROOT / "nutrients_classifier" / "data" / "raw" / "additional_foods"
)

HF_PARQUET_URL = "https://datasets-server.huggingface.co/parquet"
HF_INFO_URL = "https://datasets-server.huggingface.co/info"

NON_FOOD_CLASSES = {
    "airplanes",
    "camera",
    "car_side",
    "cellphone",
    "chair",
    "cup",
    "electric_guitar",
    "headphone",
    "lamp",
    "laptop",
    "motorbikes",
    "umbrella",
    "watch",
    "windsor_chair",
    "wrench",
}


def _get_label_names(client: httpx.Client, dataset: str) -> list[str]:
    resp = client.get(HF_INFO_URL, params={"dataset": dataset}, timeout=30)
    resp.raise_for_status()
    info = resp.json()["dataset_info"]
    cfg = next(iter(info.keys()))
    return list(info[cfg]["features"]["label"]["names"])


def _get_parquet_urls(client: httpx.Client, dataset: str, split: str) -> list[str]:
    resp = client.get(HF_PARQUET_URL, params={"dataset": dataset}, timeout=30)
    resp.raise_for_status()
    return [
        f["url"]
        for f in resp.json().get("parquet_files", [])
        if f.get("split") == split
    ]


def _download_file(client: httpx.Client, url: str, dest: Path) -> None:
    logger.info("Downloading shard %s...", url.split("/")[-1])
    for attempt in range(5):
        downloaded = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
        try:
            with client.stream("GET", url, headers=headers, timeout=180) as resp:
                if resp.status_code == 416:
                    return
                resp.raise_for_status()
                mode = "ab" if resp.status_code == 206 and downloaded > 0 else "wb"
                with dest.open(mode) as handle:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        handle.write(chunk)
            return
        except (httpx.HTTPError, OSError) as exc:
            logger.warning(
                "Download interrupted (%s); retrying (%d/5)...", exc, attempt + 1
            )
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after 5 attempts")


def _save_resized_jpeg(img_bytes: bytes, dest: Path, max_dim: int = 1024) -> None:
    with Image.open(io.BytesIO(img_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_dim, max_dim))
        rgb.save(dest, format="JPEG", quality=88)


def fetch_food101_from_parquet(
    client: httpx.Client, tmp_dir: Path, max_classes: int = 101
) -> list[tuple[str, str, str]]:
    """Extract 1 held-out validation image per class from Food-101 parquet shards."""
    existing = sorted(IMAGES_DIR.glob("food101_*.jpg"))
    rows_out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for p in existing:
        cls_name = p.stem[len("food101_") :]
        seen.add(cls_name)
        rows_out.append((p.name, cls_name, ""))

    if len(seen) >= max_classes:
        return rows_out[:max_classes]

    names = _get_label_names(client, "ethz/food101")
    urls = _get_parquet_urls(client, "ethz/food101", "validation")
    start_idx = 1 if len(seen) >= 38 else 0

    for idx, url in enumerate(urls[start_idx:], start=start_idx):
        if len(seen) >= max_classes:
            break
        shard = tmp_dir / f"food101_val_{idx}.parquet"
        _download_file(client, url, shard)
        try:
            table = pq.read_table(shard, columns=["image", "label"])
            images_col = table["image"].to_pylist()
            labels_col = table["label"].to_pylist()
            for img_dict, label_id in zip(images_col, labels_col, strict=True):
                cls_name = names[int(label_id)]
                if cls_name in seen:
                    continue
                img_bytes = (
                    img_dict.get("bytes") if isinstance(img_dict, dict) else None
                )
                if not img_bytes:
                    continue
                filename = f"food101_{cls_name}.jpg"
                _save_resized_jpeg(img_bytes, IMAGES_DIR / filename)
                seen.add(cls_name)
                rows_out.append((filename, cls_name, ""))
                if len(seen) >= max_classes:
                    break
        finally:
            shard.unlink(missing_ok=True)

    logger.info("Prepared %d Food-101 validation images.", len(rows_out))
    return rows_out


def fetch_indian_from_parquet(
    client: httpx.Client, tmp_dir: Path, per_class: int = 2, max_total: int = 36
) -> list[tuple[str, str, str]]:
    """Extract held-out Indian food test images from rajistics/indian_food_images."""
    names = _get_label_names(client, "rajistics/indian_food_images")
    urls = _get_parquet_urls(client, "rajistics/indian_food_images", "test")
    skip = {"burger", "pizza"}
    counts: dict[str, int] = {}
    rows_out: list[tuple[str, str, str]] = []

    for idx, url in enumerate(urls):
        if len(rows_out) >= max_total:
            break
        shard = tmp_dir / f"indian_test_{idx}.parquet"
        _download_file(client, url, shard)
        try:
            table = pq.read_table(shard, columns=["image", "label"])
            images_col = table["image"].to_pylist()
            labels_col = table["label"].to_pylist()
            for img_dict, label_id in zip(images_col, labels_col, strict=True):
                cls_name = names[int(label_id)]
                if cls_name in skip or counts.get(cls_name, 0) >= per_class:
                    continue
                img_bytes = (
                    img_dict.get("bytes") if isinstance(img_dict, dict) else None
                )
                if not img_bytes:
                    continue
                n = counts.get(cls_name, 0) + 1
                filename = f"indian_{cls_name}_{n:02d}.jpg"
                _save_resized_jpeg(img_bytes, IMAGES_DIR / filename)
                counts[cls_name] = n
                rows_out.append((filename, cls_name, ""))
                if len(rows_out) >= max_total:
                    break
        finally:
            shard.unlink(missing_ok=True)

    logger.info("Prepared %d Indian test images.", len(rows_out))
    return rows_out


def copy_additional_foods(per_class: int = 2) -> list[tuple[str, str, str]]:
    """Copy a small sample of everyday snacks/beverages from local additional_foods/."""
    rows_out: list[tuple[str, str, str]] = []
    if not ADDITIONAL_FOODS_DIR.exists():
        return rows_out

    for class_dir in sorted(ADDITIONAL_FOODS_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        label_name = class_dir.name
        for picked, img_path in enumerate(sorted(class_dir.glob("*.jpg"))):
            if picked >= per_class:
                break
            filename = f"snack_{label_name}_{picked + 1:02d}.jpg"
            shutil.copy2(img_path, IMAGES_DIR / filename)
            rows_out.append((filename, label_name, ""))

    logger.info("Prepared %d local snack/drink images.", len(rows_out))
    return rows_out


def fetch_non_food_from_parquet(
    client: httpx.Client, tmp_dir: Path, max_total: int = 15
) -> list[tuple[str, str, str]]:
    """Extract non-food negative control images from flwrlabs/caltech101."""
    names = _get_label_names(client, "flwrlabs/caltech101")
    urls = _get_parquet_urls(client, "flwrlabs/caltech101", "train")
    seen: set[str] = set()
    rows_out: list[tuple[str, str, str]] = []

    for idx, url in enumerate(urls):
        if len(rows_out) >= max_total:
            break
        shard = tmp_dir / f"caltech_{idx}.parquet"
        _download_file(client, url, shard)
        try:
            table = pq.read_table(shard, columns=["image", "label"])
            images_col = table["image"].to_pylist()
            labels_col = table["label"].to_pylist()
            for img_dict, label_id in zip(images_col, labels_col, strict=True):
                cls_name = names[int(label_id)]
                if cls_name not in NON_FOOD_CLASSES or cls_name in seen:
                    continue
                img_bytes = (
                    img_dict.get("bytes") if isinstance(img_dict, dict) else None
                )
                if not img_bytes:
                    continue
                filename = f"nonfood_{cls_name}.jpg"
                _save_resized_jpeg(img_bytes, IMAGES_DIR / filename)
                seen.add(cls_name)
                rows_out.append((filename, "", ""))
                if len(rows_out) >= max_total:
                    break
        finally:
            shard.unlink(missing_ok=True)

    logger.info("Prepared %d non-food negative images.", len(rows_out))
    return rows_out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    with (
        tempfile.TemporaryDirectory() as tmp_str,
        httpx.Client(follow_redirects=True) as client,
    ):
        tmp_dir = Path(tmp_str)
        records: list[tuple[str, str, str]] = []
        records.extend(fetch_food101_from_parquet(client, tmp_dir, max_classes=101))
        records.extend(
            fetch_indian_from_parquet(client, tmp_dir, per_class=2, max_total=36)
        )
        records.extend(copy_additional_foods(per_class=2))
        records.extend(fetch_non_food_from_parquet(client, tmp_dir, max_total=15))

    with LABELS_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "dishes", "grams"])
        writer.writerows(records)

    logger.info("Wrote %d evaluation entries to %s", len(records), LABELS_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
