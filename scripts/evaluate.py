"""Evaluation harness for NutriVision AI food detection, classification, and calories."""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import logging
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_DIR = REPO_ROOT / "eval_data"
DEFAULT_RESULTS_DIR = REPO_ROOT / "eval_results"
DEFAULT_BASELINE_PATH = DEFAULT_RESULTS_DIR / "baseline.json"
NON_FOOD_MARKERS = {"", "none", "non_food", "non-food", "no_food"}
MAX_DROP_PP = 1.0  # Maximum allowed regression in percentage points


@dataclass(frozen=True)
class EvalSample:
    """Single labeled evaluation sample from eval_data/labels.csv."""

    image: str
    dishes: list[str]
    grams: list[float] | None
    subset: str = "other"

    @property
    def is_non_food(self) -> bool:
        return len(self.dishes) == 0


def infer_subset(image: str, is_non_food: bool, explicit_subset: str = "") -> str:
    """Resolve dataset subset name from explicit CSV column or filename prefix."""
    cleaned = explicit_subset.strip().lower()
    if cleaned:
        return cleaned
    stem = Path(image).name.lower()
    if stem.startswith("food101_"):
        return "food101"
    if stem.startswith("indian_"):
        return "indian"
    if stem.startswith("snack_"):
        return "snacks"
    if stem.startswith("nonfood_") or is_non_food:
        return "non_food"
    return "other"


def normalize_dish_name(name: str) -> str:
    """Normalize dish names for case- and separator-insensitive matching."""
    return " ".join(name.strip().lower().replace("_", " ").replace("-", " ").split())


def parse_labels_csv(labels_path: Path) -> list[EvalSample]:
    """Parse eval_data/labels.csv into EvalSample records."""
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_path}")

    samples: list[EvalSample] = []
    with labels_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if (
            not reader.fieldnames
            or "image" not in reader.fieldnames
            or "dishes" not in reader.fieldnames
        ):
            raise ValueError(
                "labels.csv must contain at least 'image' and 'dishes' columns."
            )

        for row_idx, row in enumerate(reader, start=2):
            image = (row.get("image") or "").strip()
            if not image:
                raise ValueError(f"Row {row_idx}: 'image' column is empty.")

            raw_dishes = (row.get("dishes") or "").strip()
            if raw_dishes.lower() in NON_FOOD_MARKERS:
                dishes: list[str] = []
            else:
                dishes = [d.strip() for d in raw_dishes.split(";") if d.strip()]

            raw_grams = (row.get("grams") or "").strip()
            grams: list[float] | None = None
            if raw_grams:
                parsed_grams: list[float] = []
                for token in raw_grams.split(";"):
                    token = token.strip()
                    if not token:
                        continue
                    parsed_grams.append(float(token))
                if dishes and len(parsed_grams) != len(dishes):
                    raise ValueError(
                        f"Row {row_idx} ({image}): grams count ({len(parsed_grams)}) "
                        f"does not match dishes count ({len(dishes)})."
                    )
                if parsed_grams:
                    grams = parsed_grams

            subset = infer_subset(
                image=image,
                is_non_food=len(dishes) == 0,
                explicit_subset=row.get("subset") or "",
            )
            samples.append(
                EvalSample(image=image, dishes=dishes, grams=grams, subset=subset)
            )

    return samples


def extract_ranked_predictions(response_payload: dict[str, Any]) -> list[str]:
    """Extract normalized predicted dish names ordered by descending confidence.

    Supports both the current response shape (detections with ``food``/``conf``)
    and future top-3 candidate arrays (``top_3``).
    """
    detections = response_payload.get("detections") or []
    sorted_dets = sorted(
        detections,
        key=lambda d: float(d.get("conf", 0.0)),
        reverse=True,
    )

    ranked: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        norm = normalize_dish_name(candidate)
        if norm and norm != "unknown" and norm not in seen:
            seen.add(norm)
            ranked.append(norm)

    for det in sorted_dets:
        if det.get("food"):
            _add(str(det["food"]))
        for cand in det.get("top_3") or []:
            if isinstance(cand, dict) and cand.get("food"):
                _add(str(cand["food"]))
            elif isinstance(cand, str):
                _add(cand)

    return ranked


def extract_detected_dishes(response_payload: dict[str, Any]) -> list[str]:
    """Extract primary normalized dish name for each non-unknown detection."""
    detections = response_payload.get("detections") or []
    found: list[str] = []
    for det in detections:
        norm = normalize_dish_name(str(det.get("food", "")))
        if norm and norm != "unknown":
            found.append(norm)
    return found


def _compute_aggregate_metrics(
    records: list[dict[str, Any]],
    calories_lookup: Callable[[str], float | None] | None = None,
    include_confusion: bool = True,
) -> dict[str, Any]:
    """Compute aggregate evaluation metrics over a slice of prediction records."""
    food_records = [r for r in records if not r["sample"].is_non_food]
    non_food_records = [r for r in records if r["sample"].is_non_food]

    top1_hits = 0
    top3_hits = 0
    recalls: list[float] = []
    calorie_errors_pct: list[float] = []
    latencies_ms: list[float] = [float(r["latency_ms"]) for r in records]
    confusion: dict[str, dict[str, Any]] = {}
    confusion_preds: dict[str, Counter[str]] = defaultdict(Counter)
    confusion_totals: Counter[str] = Counter()
    confusion_top1: Counter[str] = Counter()
    confusion_top3: Counter[str] = Counter()

    for rec in food_records:
        sample: EvalSample = rec["sample"]
        response: dict[str, Any] = rec["response"]
        gt_norm = [normalize_dish_name(d) for d in sample.dishes]
        gt_set = set(gt_norm)

        ranked_preds = extract_ranked_predictions(response)
        detected_primary = set(extract_detected_dishes(response))
        top1_pred = ranked_preds[0] if ranked_preds else None
        top3_preds = ranked_preds[:3]

        if top1_pred and top1_pred in gt_set:
            top1_hits += 1
        if any(p in gt_set for p in top3_preds):
            top3_hits += 1

        # Detection recall: fraction of ground-truth dishes present in detections or top-3 candidates
        candidate_pool = detected_primary.union(top3_preds)
        matched_gt = sum(1 for g in gt_norm if g in candidate_pool)
        recalls.append(matched_gt / len(gt_norm) if gt_norm else 0.0)

        if include_confusion:
            for g in gt_norm:
                confusion_totals[g] += 1
                if top1_pred == g:
                    confusion_top1[g] += 1
                if g in top3_preds:
                    confusion_top3[g] += 1
                confusion_preds[g][top1_pred or "<none>"] += 1

        # Calorie error % where grams are provided and GT calories can be resolved
        if sample.grams and calories_lookup is not None:
            gt_total_kcal = 0.0
            resolvable = True
            for dish, g_val in zip(sample.dishes, sample.grams):
                kcal_100g = calories_lookup(dish)
                if kcal_100g is None:
                    resolvable = False
                    break
                gt_total_kcal += (g_val / 100.0) * kcal_100g

            if resolvable and gt_total_kcal > 0:
                pred_kcal = float(
                    (response.get("nutrients") or {}).get("Calories (kcal)", 0.0)
                )
                err_pct = abs(pred_kcal - gt_total_kcal) / gt_total_kcal * 100.0
                calorie_errors_pct.append(err_pct)

    non_food_false_positives = sum(
        1 for r in non_food_records if len(extract_detected_dishes(r["response"])) > 0
    )

    if include_confusion:
        for dish, total in sorted(confusion_totals.items()):
            confusion[dish] = {
                "total": total,
                "top1_hits": confusion_top1[dish],
                "top3_hits": confusion_top3[dish],
                "top_predicted_as": dict(confusion_preds[dish].most_common(5)),
            }

    num_food = len(food_records)
    num_non_food = len(non_food_records)

    result: dict[str, Any] = {
        "total_images": len(records),
        "food_images": num_food,
        "non_food_images": num_non_food,
        "top1_accuracy": round((top1_hits / num_food) * 100.0, 2) if num_food else 0.0,
        "top3_accuracy": round((top3_hits / num_food) * 100.0, 2) if num_food else 0.0,
        "mean_detection_recall": round((sum(recalls) / num_food) * 100.0, 2)
        if num_food
        else 0.0,
        "non_food_false_positives": non_food_false_positives,
        "avg_calories_error_pct": (
            round(sum(calorie_errors_pct) / len(calorie_errors_pct), 2)
            if calorie_errors_pct
            else None
        ),
        "calories_eval_count": len(calorie_errors_pct),
        "median_latency_ms": round(statistics.median(latencies_ms), 2)
        if latencies_ms
        else 0.0,
    }
    if include_confusion:
        result["per_dish_confusion"] = confusion
    return result


def compute_metrics(
    records: list[dict[str, Any]],
    calories_lookup: Callable[[str], float | None] | None = None,
) -> dict[str, Any]:
    """Compute overall and per-subset evaluation metrics from per-image records."""
    overall = _compute_aggregate_metrics(
        records, calories_lookup=calories_lookup, include_confusion=True
    )
    by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_subset[rec["sample"].subset].append(rec)

    overall["subsets"] = {
        subset_name: _compute_aggregate_metrics(
            subset_records, calories_lookup=calories_lookup, include_confusion=False
        )
        for subset_name, subset_records in sorted(by_subset.items())
    }
    return overall


def compare_with_baseline(
    current: dict[str, Any],
    baseline: dict[str, Any],
    max_drop_pp: float = MAX_DROP_PP,
) -> tuple[bool, list[str]]:
    """Compare current metrics against baseline.

    Returns (passed, messages). Fails if top3_accuracy or mean_detection_recall
    drops by more than ``max_drop_pp`` percentage points.
    """
    messages: list[str] = []
    passed = True

    for key, label in [
        ("top3_accuracy", "Top-3 Accuracy (%)"),
        ("mean_detection_recall", "Mean Detection Recall (%)"),
    ]:
        cur_val = float(current.get(key, 0.0))
        base_val = float(baseline.get(key, 0.0))
        delta = cur_val - base_val
        status = "OK"
        if delta < -max_drop_pp:
            passed = False
            status = "REGRESSION"
        messages.append(
            f"{label}: {cur_val:.2f}% vs baseline {base_val:.2f}% ({delta:+.2f} pp) [{status}]"
        )

    for key, label in [
        ("top1_accuracy", "Top-1 Accuracy (%)"),
        ("non_food_false_positives", "Non-Food FP Count"),
        ("median_latency_ms", "Median Latency (ms)"),
    ]:
        cur_val = current.get(key)
        base_val = baseline.get(key)
        if cur_val is not None and base_val is not None:
            delta = float(cur_val) - float(base_val)
            messages.append(f"{label}: {cur_val} vs baseline {base_val} ({delta:+.2f})")

    return passed, messages


def _load_current_pipeline() -> tuple[
    Callable[[Path], dict[str, Any]], Callable[[str], float | None]
]:
    """Lazily import the current FastAPI inference pipeline and NutritionEngine."""
    backend_dir = REPO_ROOT / "nutrients_classifier"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    src_dir = backend_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    # Avoid permission issues in restricted home dirs when Ultralytics/Keras initialize
    scratch_cfg = REPO_ROOT / ".cache"
    scratch_cfg.mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(scratch_cfg))
    os.environ.setdefault("KERAS_HOME", str(scratch_cfg))

    import types

    from starlette.datastructures import UploadFile

    try:
        import api  # type: ignore
    except ImportError as exc:
        if "sqlalchemy" not in str(exc) and "DLL load failed" not in str(exc):
            raise
        logger.warning(
            "SQLAlchemy unavailable (%s); stubbing DB modules for vision-only eval.",
            exc,
        )
        sys.modules.pop("api", None)
        sys.modules.pop("database", None)
        sys.modules.pop("models", None)

        class _DummyMeta:
            @staticmethod
            def create_all(**_: Any) -> None:
                return None

        class _DummyBase:
            metadata = _DummyMeta()

        db_stub = types.ModuleType("database")
        db_stub.engine = None  # type: ignore[attr-defined]
        db_stub.Base = _DummyBase  # type: ignore[attr-defined]
        db_stub.get_db = lambda: None  # type: ignore[attr-defined]

        models_stub = types.ModuleType("models")
        models_stub.Base = _DummyBase  # type: ignore[attr-defined]

        sys.modules["database"] = db_stub
        sys.modules["models"] = models_stub
        import api  # type: ignore

    def infer(image_path: Path) -> dict[str, Any]:
        raw = image_path.read_bytes()
        upload = UploadFile(file=io.BytesIO(raw), filename=image_path.name)
        response = asyncio.run(api.analyze_image(upload))
        return json.loads(response.body.decode("utf-8"))

    def lookup_kcal(dish: str) -> float | None:
        for candidate in (dish.strip().lower(), dish.strip().lower().replace(" ", "_")):
            try:
                nutrients = api.engine.get_nutrition_per_100g(candidate)
                return float(nutrients.get("Calories (kcal)", 0.0))
            except (ValueError, KeyError, TypeError) as exc:
                logger.debug("Calories lookup miss for %s: %s", candidate, exc)
        return None

    return infer, lookup_kcal


def format_summary_table(metrics: dict[str, Any]) -> str:
    """Format a compact human-readable evaluation summary table."""
    cal_err = (
        f"{metrics['avg_calories_error_pct']:.2f}% (n={metrics['calories_eval_count']})"
        if metrics["avg_calories_error_pct"] is not None
        else "N/A"
    )
    rows = [
        ("Total Images", str(metrics["total_images"])),
        (
            "Food / Non-Food Images",
            f"{metrics['food_images']} / {metrics['non_food_images']}",
        ),
        ("Top-1 Accuracy", f"{metrics['top1_accuracy']:.2f}%"),
        ("Top-3 Accuracy", f"{metrics['top3_accuracy']:.2f}%"),
        ("Mean Detection Recall", f"{metrics['mean_detection_recall']:.2f}%"),
        ("Non-Food False Positives", str(metrics["non_food_false_positives"])),
        ("Avg Calories Error", cal_err),
        ("Median Latency", f"{metrics['median_latency_ms']:.2f} ms"),
    ]
    width = max(len(k) for k, _ in rows) + 2
    lines = ["+" + "-" * (width + 22) + "+"]
    lines.append(f"| {'Metric':<{width}} | {'Value':<17} |")
    lines.append("+" + "-" * (width + 22) + "+")
    for k, v in rows:
        lines.append(f"| {k:<{width}} | {v:<17} |")
    lines.append("+" + "-" * (width + 22) + "+")
    subsets = metrics.get("subsets") or {}
    if subsets:
        lines.append("\nPer-Subset Breakdown:")
        header = f"| {'Subset':<10} | {'N':>3} | {'Top-1':>7} | {'Top-3':>7} | {'Recall':>7} | {'FP':>3} | {'Med ms':>8} |"
        lines.append("+" + "-" * (len(header) - 2) + "+")
        lines.append(header)
        lines.append("+" + "-" * (len(header) - 2) + "+")
        for name, sub in subsets.items():
            lines.append(
                f"| {name:<10} | {sub['total_images']:>3} | "
                f"{sub['top1_accuracy']:>6.2f}% | {sub['top3_accuracy']:>6.2f}% | "
                f"{sub['mean_detection_recall']:>6.2f}% | {sub['non_food_false_positives']:>3} | "
                f"{sub['median_latency_ms']:>8.1f} |"
            )
        lines.append("+" + "-" * (len(header) - 2) + "+")
    return "\n".join(lines)


def run_evaluation(
    eval_dir: Path,
    output_path: Path | None,
    compare: bool,
    baseline_path: Path,
    notes: str | None = None,
    infer_fn: Callable[[Path], dict[str, Any]] | None = None,
    calories_lookup: Callable[[str], float | None] | None = None,
) -> int:
    """Execute evaluation over eval_dir and optionally compare against baseline."""
    labels_path = eval_dir / "labels.csv"
    images_dir = eval_dir / "images"
    samples = parse_labels_csv(labels_path)
    if not samples:
        logger.error("No samples found in %s", labels_path)
        return 1

    if infer_fn is None or calories_lookup is None:
        loaded_infer, loaded_lookup = _load_current_pipeline()
        infer_fn = infer_fn or loaded_infer
        calories_lookup = calories_lookup or loaded_lookup

    records: list[dict[str, Any]] = []
    for sample in samples:
        img_path = images_dir / sample.image
        if not img_path.exists():
            raise FileNotFoundError(f"Evaluation image missing: {img_path}")
        t0 = time.perf_counter()
        response = infer_fn(img_path)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        records.append(
            {"sample": sample, "response": response, "latency_ms": latency_ms}
        )

    metrics = compute_metrics(records, calories_lookup=calories_lookup)
    metrics["timestamp_utc"] = datetime.now(UTC).isoformat()
    metrics["eval_dir"] = str(eval_dir)
    if notes:
        metrics["notes"] = notes

    if output_path is None:
        DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        output_path = DEFAULT_RESULTS_DIR / f"{stamp}.json"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(format_summary_table(metrics))
    print(f"Saved evaluation results to {output_path}")

    if compare:
        if not baseline_path.exists():
            logger.error("Baseline file not found for --compare: %s", baseline_path)
            return 1
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        passed, msgs = compare_with_baseline(metrics, baseline)
        print("\nBaseline Comparison:")
        for msg in msgs:
            print(f"  - {msg}")
        if not passed:
            return 1

    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Evaluate NutriVision AI inference pipeline."
    )
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--compare", action="store_true", help="Compare against baseline.json"
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument(
        "--notes", type=str, default=None, help="Optional run notes stored in JSON"
    )
    args = parser.parse_args(argv)

    try:
        return run_evaluation(
            eval_dir=args.eval_dir,
            output_path=args.output,
            compare=args.compare,
            baseline_path=args.baseline,
            notes=args.notes,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
