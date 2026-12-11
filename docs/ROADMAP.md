# NutriVision AI Upgrade — Project Roadmap

**Vision:** A free, installable, reliable food-photo nutrition tracker that works well on Indian meals and can be used safely by the general public.
**Context:** Grounded in [AUDIT.md](../AUDIT.md) and governed by [AGENTS.md](../AGENTS.md).

---

## Phase 1 — Accuracy and Honesty
**Goal:** Stop hiding model uncertainty; surface calibrated top-3 choices, reject non-food images, and centralize configuration.

### Requirements
- Replace scattered env vars/magic constants (`MIN_CLASS_CONF`, `YOLO_MIN_CONF`, `FORCE_ACCEPT_DETECTIONS`) with one Pydantic `Settings` module.
- Remove `FORCE_ACCEPT_DETECTIONS` from production paths (dev-only flag, blocked when `ENV=production`).
- Calibrate classifier probabilities via temperature scaling on a held-out split and store temperature metadata alongside the model.
- Update `/api/analyze` response schema to return `top_3` calibrated candidates, `status` (`confident`, `uncertain`, `unknown`), bounding boxes, and explicit `"no food detected"` non-food rejection.
- Update React `Analyze.jsx` to show tappable top-3 chips + dish search for `uncertain`/`unknown` items, live gram editing with instant recalculation, and loading/error/empty states.
- Resolve `app.py` (Gradio) duplication by removing it or routing it through one shared `src/inference.py` module.

### Success Criteria
- Zero scattered confidence constants outside the central `Settings` module.
- Expected Calibration Error (ECE) improves after temperature scaling.
- Non-food false positives on `eval_data/` are at or near zero without dropping top-3 accuracy or detection recall vs `eval_results/baseline.json`.
- Zero duplicated inference code between `api.py` and `app.py`.

### Verification Steps
- Threshold sweep documented in `docs/threshold_sweep.md`.
- `ruff check .`, `black --check .`, `pytest` (unit threshold tests, API contract tests), and frontend tests exit `0`.
- `python scripts/evaluate.py --compare` exits `0`.

---

## Phase 2 — Nutrition Data (IFCT First)
**Goal:** Accurate, source-attributed nutrition for Indian and global dishes with per-100g and per-serving scaling.

### Requirements
- Design normalized nutrition SQL tables + loader (`food_id`, `source`, `name`, `aliases`, per-100g macros/micros, `typical_serving_g`, `density_g_per_ml`, `cooked_or_raw`).
- Implement `scripts/ingest_ifct.py` for licensed IFCT 2017 data with unit validation, outlier checks, and rejection report.
- Add editable YAML composite recipes (`data/recipes/`) for multi-ingredient Indian dishes (biryani, sambar, dosa, idli, paneer butter masala, etc.).
- Map every Food-101 and Indian classifier class to a verified nutrition row or recipe in `docs/class_nutrition_mapping.csv`.
- Implement strict lookup chain in `src/nutrition_engine.py`: exact recipe → IFCT → USDA → OpenFoodFacts (packaged only) → `unknown` (closest match flagged approximate), with source & confidence labels and meal totals.
- Fix existing unit/field mismatches (`sodium_100g` g→mg in barcode scan, `carbs` vs `carb` in database search, non-zero macro logging in `Analyze.jsx`).

### Success Criteria
- 100% of classifier classes mapped (or explicitly flagged `needs_review` in `NEEDS_REVIEW.md`, never fabricated).
- Every mapped row passes Atwater sanity check (`energy_kcal` within 15% of `4*P + 4*C + 9*F` unless noted).
- 20 dishes spot-checked by hand against IFCT/USDA source tables.

### Verification Steps
- `python scripts/check_mapping.py` exits `0`.
- `pytest` unit tests for unit conversions (cooked/raw, g/ml, mg/g) and lookup fallback order pass.

---

## Phase 3 — Multi-Model Router
**Goal:** Combine specialized models cleanly, using a vision-LLM fallback only when local classifiers are uncertain.

### Requirements
- Build lazy-loading `src/models/registry.py` with version, task, input spec, health check, and cost/latency metadata.
- Route per crop: YOLO localization → local classifier → if below confident threshold, Gemini 4 Hydrogen (`gemini-4-hydrogen`) via the current `google-genai` SDK returning strict JSON (`dish_name`, `cuisine`, `main_ingredients`, `cooking_method`, `confidence`) → alias/fuzzy DB match → `uncertain` fallback if still low.
- Optional feature-flagged CLIP/SigLIP second opinion, nutrition-label OCR, and barcode scanner.
- LLM safeguards: timeout, exponential backoff, per-user & global daily budget caps, image-hash cache, EXIF/GPS stripping, opt-in user privacy toggle, and prompt-injection isolation (treat image text as data).
- Expose decision logging + `/metrics`, and migrate `/api/chat` to `gemini-4-hydrogen` through the same wrapper.

### Success Criteria
- Top-3 accuracy improves over Phase 1 without increasing non-food false positives.
- Fallback cost remains within the configured budget per 1,000 images.
- Core photo analysis still works gracefully when the LLM API is unreachable or over budget.

### Verification Steps
- `pytest` suite using mocked models and recorded golden LLM responses passes.
- `python scripts/evaluate.py --compare` shows improvement over Phase 1, with tuning log in `docs/router_tuning.md`.

---

## Phase 4 — Production Platform
**Goal:** Restart-safe, observable, containerized deployment on Cloud Run + managed Postgres + object storage.

### Requirements
- Migrate SQLite to PostgreSQL (SQLAlchemy + Alembic migrations + data migration script).
- Store uploaded photos in S3/R2 object storage with signed URLs, size/MIME limits, and 30-day TTL unless saved.
- Add bcrypt password hashing, JWT access/refresh tokens, login rate limiting, password reset/email verification stubs, account deletion, and strict origin CORS.
- Export classifier + YOLO to ONNX (quantized where valid), run inference via ONNX Runtime without TensorFlow in production containers, and fetch versioned weights at startup (not baked into git).
- Version routes under `/v1`, add `/health`, `/ready`, `/metrics` (Prometheus), structured JSON logging with request IDs, Sentry error tracking, and multi-stage non-root Dockerfiles.
- Configure GitHub Actions CI/CD (lint, test, image build, subset eval, secret/dependency scans, staging/prod deploy) and write `docs/deploy.md`.

### Success Criteria
- ONNX vs original model max probability diff `< 0.01` and `100%` top-1 agreement on `eval_data/`.
- Staging deployment persists data across container restarts and passes load test (`p50`/`p95` latency & cost/1,000 requests documented).
- Zero secrets or critical vulnerabilities in CI scans.

### Verification Steps
- `python scripts/check_onnx_parity.py` exits `0`.
- Full API test suite passes against `docker-compose up --build` containers.
- Load test (`k6`/`locust`) report recorded and staging URL verified from mobile.

---

## Phase 5 — Portion Estimation
**Goal:** Estimate gram ranges with explicit uncertainty rather than naive bounding-box heuristics.

### Requirements
- Upgrade detection boxes to segmentation masks (YOLO-seg vs optional SAM 2 benchmarked on latency/quality).
- Detect reference objects (plate/bowl defaults or user-selected coin/card) to compute pixels-per-cm; mark `'low confidence'` when absent.
- Add monocular depth estimation (Depth Anything V2, ONNX if feasible) to estimate volume from masks.
- Maintain `data/density.yaml` (density, shape factor, cooked-state corrections with sources) and calibrate against weighed samples / Nutrition5k.
- Output `(low, best, high)` gram and nutrition ranges + confidence label; add interactive gram slider in UI that persists user corrections.
- Fall back to dish-typical serving ranges if segmentation fails.

### Success Criteria
- Mean absolute percentage error (MAPE) per food group measured and documented in `docs/portion_tuning.md`.
- UI always displays ranges and uncertainty rather than single-point false precision.

### Verification Steps
- `python scripts/evaluate_portions.py` runs cleanly and reports non-blocking metrics in CI.

---

## Phase 6 — Feedback Loop and Retraining
**Goal:** Continuously improve models from opted-in user corrections without data leakage or label poisoning.

### Requirements
- Add explicit opt-in consent setting (`"Use my corrected photos to improve the model"`, default OFF).
- Store predictions, model version, confidence, and user corrections; build admin-only moderation queue to approve/reject labels.
- Build `scripts/export_training_set.py` (EXIF removal, deduplication, class balancing, frozen test split).
- Finalize `train_custom_model.py` and `finetune_model.py` (config-driven, deterministic seeds, mixed precision, augmentations, early stopping, MLflow/W&B tracking) and benchmark EfficientNetV2 / ConvNeXt backbones.
- Add versioned model registry with shadow mode, frozen-test promotion gate, instant rollback, new-dish onboarding guide, and drift/fallback monitoring dashboard.

### Success Criteria
- Zero corrupt images, cross-split duplicates, or train/test leakage.
- End-to-end sample cycle (correct → approve → export → train → evaluate → promote/reject → rollback) succeeds.

### Verification Steps
- `python scripts/validate_dataset.py` exits `0`.
- `scripts/evaluate.py --compare` passes before model promotion.

---

## Phase 7 — PWA and Offline
**Goal:** Installable mobile-first web app usable on weak or intermittent connections.

### Requirements
- Add PWA manifest, icons, service worker caching, offline fallback page, and install prompt.
- Add mobile-first camera UI with plate framing guide, client-side resize/compression (`<= 1280px`), upload progress, retries, and background sync queue.
- Enable offline manual logging from a cached local Indian food list with conflict resolution on sync.
- Optionally export a lightweight on-device classifier (top ~100 dishes via ONNX Runtime Web/TFLite) for fast first-guess UX while keeping server authoritative.
- Ensure keyboard navigation, screen reader ARIA labels, contrast, large tap targets, and i18n structure (English, Tamil, Hindi).

### Success Criteria
- Lighthouse Performance, Accessibility, and PWA scores `>= 90`.
- Optional on-device model keeps initial load `< 3s` on mid-range mobile.
- Installs and works offline/throttled on real Android and iOS devices.

### Verification Steps
- Playwright E2E suite (signup, upload, chip correction, portion edit, dashboard, offline queue) + Lighthouse CI pass.

---

## Phase 8 — Trust, Privacy, and Launch
**Goal:** Safe, compliant, documented, and abuse-resistant public v1.0.0 launch.

### Requirements
- Add prominent estimate/non-medical-advice disclaimers, extra caution copy for medical conditions, and strict nutritionist chat guardrails refusing diagnosis.
- Publish draft Privacy Policy & Terms, self-serve data export, hard data deletion (removing photos + DB rows), retention controls, consent flows, and PII/image-free logging.
- Enforce per-user/per-IP rate limits, upload malware/type/size checks, signup CAPTCHA option, and daily LLM budget caps.
- Complete dependency audit, secret scan, OWASP Top-10 checklist, and cross-user isolation tests.
- Rewrite `README.md` with architecture diagram, model cards, contributing guide, ADRs, launch kit (demo script, feedback form, 20-user beta plan), `v1.0.0` tag, changelog, and rollback runbook.

### Success Criteria
- Beta users can sign up, analyze/log meals, export, and delete accounts on production URL.
- Cross-user isolation and chat guardrail tests pass; monitoring alerts fire in a test drill.

### Verification Steps
- Full uninterrupted release check: lint, type check, unit/API tests, `evaluate.py --compare`, `evaluate_portions.py`, Playwright E2E, Lighthouse CI, container build, dependency audit, and secret scan all exit `0`.
