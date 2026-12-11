# NutriVision AI (`kart-alt/diet-classifier`) — Technical Audit

> **Scope & Status:** Read-only audit conducted on branch `phase-0-foundation` across the full repository (`nutrients_classifier/` backend, React + Vite frontend, Gradio alt UI, training/data scripts, Dockerfiles, and `render.yaml`). No application code was modified.
> **Note on Alt UI:** The prompt pack references a Streamlit alt UI; the actual alternate UI in this repo is **Gradio** (`nutrients_classifier/app.py`).

---

## 1. Architecture Map (Photo Upload → Nutrition Response)

### Primary Flow: React SPA → FastAPI (`/api/analyze`)
1. **Image capture/upload (Frontend):**
   - `nutrients_classifier/frontend/src/pages/Analyze.jsx`:
     - `handleFileChange()` (L28–37) or `captureWebcam()` (L39–53) stores a `File` in React state and creates a local preview URL.
     - `analyzeImage()` (L167–194) posts `multipart/form-data` (`file`) to `${VITE_API_URL || 'http://127.0.0.1:8000'}/api/analyze`.
2. **Image decoding & region proposal (Backend):**
   - `nutrients_classifier/api.py`: `analyze_image()` (L202–322) awaits `file.read()` and decodes via `PIL.Image.open(...).convert("RGB")` (L204–205).
   - If `object_detector` (`YOLOv8n`) loaded, runs `object_detector(image, conf=max(0.4, YOLO_MIN_CONF))` (L211–219), then custom `nms_boxes(yolo_results, 0.4)` (L154–175, L220).
   - Unconditionally runs `detect_food_regions(image, classifier, label_map, 4)` (L177–188, L223) — slicing the image into a 4×4 grid (16 crops) and classifying each cell via `classify_crop(crop)` (L111–151). *(Note: `classifier_model` and `label_map_dict` parameters to `detect_food_regions` are ignored; it uses module globals.)*
   - If YOLO found zero boxes, creates one full-image fallback box `[(0, 0, w, h)]` labeled `'meal'` (L225–228).
3. **Per-box classification & portion estimation (Backend):**
   - Loops over YOLO boxes (L232–261), skipping 19 COCO non-food classes (`non_food` set, L230, L237).
   - **Branch A (`yc != 'meal'`):** Skips the food CNNs completely! Looks up `yolo_to_food_mapping[yc.lower()]` (L250–254), sets `conf = yconf * 100`, and sets `est_grams = max(50.0, area_ratio * 700.0)` (L256).
   - **Branch B (`yc == 'meal'` or falsy):** Calls `classify_crop(crop_img, ar)` (L111–151, L258), which resizes to `224×224`, divides by `255.0`, runs both `classifier` (Food-101) and `indian_classifier` (Indian-80), picks whichever single model has higher `max_prob` (if `>= 0.02`), and estimates grams via `portion_estimator` (if loaded) or `max(50.0, area_ratio * 700.0)` / `200.0`.
   - Filters by `FORCE_ACCEPT_DETECTIONS or (food_name != "Unknown" and conf > MIN_CLASS_CONF)` (L260).
   - Appends non-overlapping `grid_detections` (overlap check uses simple AABB intersection, not IoU, L263–270).
4. **Nutrition computation & response (Backend):**
   - Calls `engine.compute_plate_nutrition(compute_list)` (`nutrients_classifier/src/nutrition_engine.py:104–143`), which calls `get_nutrition_per_100g()` (L47–102) per item and scales by `grams / 100.0`.
   - Re-queries `engine.get_nutrition_per_100g(d['food'].lower())` inside `api.py:283` to attach per-item `calories`, attaches `emoji` via `get_emoji_for_food()` (L190–200), and attaches hardcoded `FOOD_TIPS` / `HEALTHY_ALTERNATIVES` (L90–109, L297–304).
   - Returns `JSONResponse` with `detections`, `nutrients` (10 keys), `insights`, and `image_size` (L306–322).
5. **Rendering & persistence (Frontend):**
   - `Analyze.jsx`: `drawBoundingBoxes()` (L95–133) draws boxes on `<canvas>`, renders macro/micro/insight tabs (L285–379), and calls `saveMealToDatabase(data)` (L135–165), which `POST`s each detection to `/api/meals` (`api.py:380–386`, SQLAlchemy `MealLog` in `nutrients_classifier/models.py:15–29`).

### Secondary Flows
- **Barcode flow (Frontend-only lookup):** `BarcodeScanner.jsx` (`Html5QrcodeScanner`) → `Analyze.jsx:handleBarcodeScanned()` (L55–93) fetches `https://world.openfoodfacts.org/api/v0/product/{barcode}.json`, builds a mock 100 g `results` object, and calls `saveMealToDatabase()`.
- **Auth & Tracker/Analytics:** `Login.jsx` → `POST /api/auth/register` or `/api/auth/login` (`api.py:350–368`) → stores `{id, username}` in `localStorage` (`AuthContext.jsx:16–19`) → `Tracker.jsx` & `Analytics.jsx` call `GET /api/meals?user_id=...` (`api.py:388–398`).
- **Database Search:** `Database.jsx` → `GET /api/database/search?q=...` (`api.py:333–336`) → `NutritionEngine.search_database()` (`nutrition_engine.py:145–165`).
- **AI Nutritionist Chat:** `Chatbot.jsx` → `POST /api/chat` (`api.py:414–441`) queries today's `MealLog` rows for `req.user_id` and calls `google.generativeai.GenerativeModel('gemini-2.5-flash')`.
- **Alternate Gradio UI:** `nutrients_classifier/app.py:process_image()` (L394–519) duplicates the entire YOLO + `classify_crop` + grid + `NutritionEngine` pipeline (minus `indian_classifier`!) and generates Matplotlib charts + ReportLab PDF (`src/utils.py`).
- **CLI Predictor:** `nutrients_classifier/src/predict.py:main()` (L29–104) runs single-image Top-3 classification using only `food_classifier_custom.h5` (no YOLO, no `indian_classifier`).

---

## 2. Model Inventory

| Model / Artifact | Purpose | Architecture | Input Size | Classes | Location on Disk | How Loaded | File Size | Status / Findings |
|---|---|---|---|---|---|---|---|---|
| **Food-101 Classifier** | Primary global dish classifier | Unknown on-disk due to corruption (`train_model.py` defines a custom 5-block ResNet+SE CNN; `transfer_learning_finetune.py` uses MobileNetV2; `generate_notebook.py` expects EfficientNetB0) | `224×224×3` (`[0,1]` RGB) | 101 (`data/processed/label_map.json`) | `nutrients_classifier/models/food_classifier_custom.h5` | `tf.keras.models.load_model(..., compile=False)` / `load_model(...)` in `api.py:39`, `app.py:37`, `predict.py:15` | **546,789,568 bytes (~521.5 MiB)** | **CORRUPTED ON DISK:** Magic bytes are `b'\xef\xbf\xbdHDF\n...'` instead of `b'\x89HDF\r\n...'`; every byte `>= 0x80` was replaced with UTF-8 `U+FFFD` (`\xef\xbf\xbd`). Fails to load (`h5py` raises `file signature not found`), so `api.py` silently sets `classifier = None`. |
| **Indian Food Classifier** | Indian dish classifier | `MobileNetV2` (`include_top=False`, ImageNet) + GAP + `Dense(128, relu)` + `Dropout(0.3)` + `Dense(80, softmax)` (158 layers, built by `train_custom_model.py:144–163`) | `224×224×3` (`[0,1]` RGB) | 80 (`data/processed/indian_label_map.json`) | `nutrients_classifier/models/indian_food_model.h5` | `tf.keras.models.load_model(...)` in `api.py:61` *(not loaded in `app.py` or `predict.py`)* | **11,663,528 bytes (~11.1 MiB)** | Valid HDF5 (`\x89HDF\r\n`). Only loaded in `api.py`, not `app.py` or `predict.py`. |
| **Portion Estimator** | Grams regression head | Intended by `train_model.py:152–162` (`Dense(256)->Dense(64)->Dense(1)`), untrained mock | `224×224×3` | 1 scalar (grams) | `nutrients_classifier/models/portion_estimator.h5` | `tf.keras.models.load_model(...)` in `api.py:46`, `app.py:44`, `predict.py:21` | **Missing (0 B)** | **Does not exist on disk.** `api.py:48–49` silently falls back to `portion_estimator = None` (area-ratio heuristic). |
| **Object Detector** | Dish/object bounding boxes | Ultralytics `YOLOv8n` (PyTorch `.pt`) | Default 640px Ultralytics preprocessing | 80 COCO classes | `nutrients_classifier/yolov8n.pt` (and duplicate `yolov8n.pt` at repo root) | `YOLO(str(base_dir / "yolov8n.pt"))` in `api.py:72`, `app.py:60` | **6,549,796 bytes (~6.2 MiB)** each | Valid `.pt` file, duplicated at root and `nutrients_classifier/`. Ignored by `.gitignore` (`*.pt`) and not copied in `Dockerfile.backend`. |
| **Nutritionist LLM** | Conversational diet chat | `gemini-2.5-flash` (cloud API) | Text prompt | N/A | Remote API (`google.generativeai`) | `genai.GenerativeModel('gemini-2.5-flash')` in `api.py:408` | N/A | Uses deprecated `google-generativeai` package while `requirements-render.txt` installs `google-genai`. |

*(Note: `models/`, `*.h5`, and `*.pt` are excluded from git via `.gitignore:12–17`, so clean clones do not contain any model weights.)*

---

## 3. Config and Thresholds

There is **no central configuration module**. Environment variables and magic constants are scattered across `api.py`, `app.py`, `render.yaml`, `docker-compose.yml`, and frontend pages:

| Name | Where Defined | Default / Value | Effect & Behavior |
|---|---|---|---|
| `MIN_CLASS_CONF` | `api.py:35`, `app.py:33`, `render.yaml:15–16` (`debug_run.py:8` sets `'5'`) | `"0.01"` (`float`) | `api.py:260`: `conf > MIN_CLASS_CONF` where `conf` is already **0–100 percentage** (`max_prob * 100` or `yconf * 100`). Thus `0.01` means **0.01%** (effectively accepts almost anything once past the `0.02` gate!). |
| `YOLO_MIN_CONF` | `api.py:36`, `app.py:34`, `render.yaml:17–18` | `"0.05"` (`float`) | Passed as `conf=max(0.4, YOLO_MIN_CONF)` (`api.py:212`, `app.py:404`). Any configured value `< 0.4` (including the `"0.05"` default) is silently overridden to **0.40**. |
| `FORCE_ACCEPT_DETECTIONS` | `api.py:34`, `app.py:32`, `render.yaml:13–14`, `debug_run.py:7` | `"0"` (`bool`) | When `"1"`, `api.py:260` bypasses `food_name != "Unknown" and conf > MIN_CLASS_CONF`, emitting `"Unknown"` detections with `0.0` confidence into nutrition calculation (causing `ValueError` warnings in `NutritionEngine`). |
| `DEBUG_DETAILED` | `api.py:33`, `app.py:31`, `debug_run.py:6` | `"0"` (`bool`) | **Dead flag:** read from env but never referenced anywhere in `api.py` or `app.py`. |
| Hardcoded `0.02` | `api.py:123, 135`, `app.py:329` | `0.02` (probability, i.e., **2%**) | Rejects CNN prediction as `"Unknown"` if `max_prob < 0.02`. Note: for 101 classes uniform random is ~0.0099 and for 80 classes ~0.0125, so **2% confidence is accepted as a confident dish**. |
| Hardcoded `> 0.5` | `api.py:186, 264`, `app.py:386, 465` | `0.5` (**0.5%**, since `conf` is 0–100!) | `detect_food_regions()` compares `conf > 0.5` on a 0–100 scale (`max_prob * 100`), so **0.5% probability** passes! (Actually redundant because `classify_crop` already floors at `0.02` = 2%!) |
| Hardcoded NMS IoU | `api.py:154, 220`, `app.py:350, 412` | `0.4` (call) / `0.5` (fn default) | `nms_boxes()` sorts by **bounding-box area**, NOT confidence score (`api.py:156`), so a larger low-confidence box suppresses a smaller high-confidence box. |
| Hardcoded `700.0` / `50.0` / `200.0` | `api.py:144, 147, 149, 256, 270` | `700.0`, `min 50g`, `fallback 200g` | Heuristic portion formula `max(50.0, area_ratio * 700.0)`; full-image fallback box (`area_ratio = 1.0`) always yields **700 g** per dish! |
| Hardcoded fuzzy score | `nutrition_engine.py:86`, `preprocess.py:112` | `>= 60` (Levenshtein ratio) | Accepts fuzzy food matches down to score `60`, producing wrong-food nutrition lookups (see Section 4). |
| `GOOGLE_API_KEY` vs `GEMINI_API_KEY` | `api.py:405` vs `render.yaml:11` vs `docker-compose.yml:11` | Hardcoded key fallback in `api.py:405` | `api.py` reads `GOOGLE_API_KEY`; `render.yaml` sets `GEMINI_API_KEY`; `docker-compose.yml` sets `OPENAI_API_KEY`. |
| `GRADIO_SERVER_PORT` | `app.py:1039` | `"7861"` | Controls Gradio server port. |
| `VITE_API_URL` | 6 frontend files (`Analyze.jsx:8`, `Login.jsx:6`, `Tracker.jsx:6`, `Analytics.jsx:6`, `Database.jsx:6`, `Chatbot.jsx:5`) | `'http://127.0.0.1:8000'` | Duplicated across 6 files instead of one shared API client module. |

---

## 4. Data, Units, Portions & Class-to-Nutrition Mismatches

### Lookup Mechanism (`nutrients_classifier/src/nutrition_engine.py`)
1. **Beverage special-case** (`nutrition_engine.py:50–63`): `['cup', 'beverage', 'drink', 'coca_cola', 'coke', 'cola']` returns hardcoded 42 kcal / 100 ml values.
2. **Exact JSON mapping** (`nutrition_engine.py:66–81`): Checks `data/processed/nutrition_mapping.json`. **This file does not exist in the repo** (`data/processed/` only contains `label_map.json`, `indian_label_map.json`, and `yolo_to_nutrition_mapping.json`), so `self.exact_mapping` is always `{}`.
3. **Fallback CSV + Fuzzy matching** (`nutrition_engine.py:84–99`): Reads `data/raw/food_nutrition.csv` (only **84 unique food rows**; note `usda_nutrients.csv` with 335 rows is **never loaded** by `NutritionEngine` and contains `"t"` trace strings, comma-formatted numbers like `"1,419"`, and per-`Measure` rather than per-100g values). Uses `fuzzywuzzy.process.extractOne()` with `score >= 60`.
4. **Failure behavior** (`nutrition_engine.py:102, 135–141`): Raises `ValueError`, which `compute_plate_nutrition()` catches and logs to stdout while omitting the item's calories/macros (returning `0` in `api.py:283–285`).

### Measured Class-to-Nutrition Coverage & Mismatches
Running `NutritionEngine` directly against all repo label maps reveals severe coverage gaps and silent wrong matches (note: `api.py` also calls `.title()` in `classify_crop` and passes lowercase or title-case inconsistently; `food_nutrition.csv` keys are `snake_case`, so even exact-name hits often fall into fuzzy matching if case/underscores differ):

- **Food-101 (`label_map.json`, 101 classes):**
  - **39** exact `food_nutrition.csv` key matches
  - **26** fuzzy matches (`score >= 60`), including egregious mismatches at score 60–64:
    - `clam_chowder` → `pho` (60)
    - `croque_madame` → `ramen` (60)
    - `french_onion_soup` → `nachos` (60)
    - `fried_calamari` → `sambar` (60)
    - `hot_and_sour_soup` → `pho` (60)
    - `huevos_rancheros` → `nachos` (60)
    - `macaroni_and_cheese` → `cheesecake` (60)
    - `paella` → `palak_paneer` (60)
    - `pork_chop` → `pho` (60)
    - `poutine` → `pho` (60)
    - `shrimp_and_grits` → `shrikhand` (60)
    - `strawberry_shortcake` → `pho` (60)
    - `churros` → `nachos` (62)
    - `macarons` → `tacos` (62)
    - `grilled_cheese_sandwich` → `dosa` (64)
  - **36** completely unmapped (`score < 60` → raises `ValueError`, returns 0 kcal): `beet_salad`, `beignets`, `bibimbap`, `bread_pudding`, `bruschetta`, `cannoli`, `carrot_cake`, `ceviche`, `chicken_quesadilla`, `club_sandwich`, `creme_brulee`, `deviled_eggs`, `dumplings`, `edamame`, `escargots`, `filet_mignon`, `fish_and_chips`, `frozen_yogurt`, `garlic_bread`, `gnocchi`, `greek_salad`, `gyoza`, `hummus`, `lobster_bisque`, `lobster_roll_sandwich`, `miso_soup`, `mussels`, `onion_rings`, `oysters`, `peking_duck`, `prime_rib`, `red_velvet_cake`, `risotto`, `scallops`, `takoyaki`, `tuna_tartare`.

- **Indian Food (`indian_label_map.json`, 80 classes):**
  - **32** exact matches
  - **24** fuzzy matches, including wrong dishes:
    - `anarsa` → `caesar_salad` (60)
    - `boondi` → `eggs_benedict` (60)
    - `chhena_kheeri` → `sheera` (60)
    - `chikki` → `chicken_curry` (60)
    - `kadhi_pakoda` → `kofta` (60)
    - `maach_jhol` → `pho` (60)
    - `doodhpak` → `modak` (62)
    - `kachori` → `nachos` (62)
    - `kakinada_khaja` → `naan` (68)
    - `kalakand` → `naan` (68)
    - `litti_chokha` → `poha` (68)
  - **24** completely unmapped (`score < 60`): `aloo_matar`, `aloo_shimla_mirch`, `ariselu`, `bandar_laddu`, `basundi`, `cham_cham`, `daal_puri`, `dharwad_pedha`, `double_ka_meetha`, `gavvalu`, `ghevar`, `imarti`, `kajjikaya`, `ledikeni`, `lyangcha`, `malapua`, `misi_roti`, `misti_doi`, `pithe`, `qubani_ka_meetha`, `rabri`, `sandesh`, `shankarpali`, `sutar_feni`.

- **YOLO Mapping (`yolo_to_nutrition_mapping.json`, 35 food keys; 8 non-food keys have `[]`):**
  - Only **6** exact matches among primary mapped targets (`yolo_to_nutrition_mapping.json` maps e.g. `"carrot" -> ["carrot"]`, `"banana" -> ["banana"]`, `"potato" -> ["potato", "french_fries"]`, which are NOT in `food_nutrition.csv`!).
  - **16** fuzzy mismatches: `carrot` → `parotta` (62), `tomato` → `french_toast` (66), `banana` → `naan` (68), `potato` → `poha` (68), `corn` → `poornalu` (68), `apple` → `apple_pie` (90).
  - **13** unmapped: `sandwich`, `broccoli`, `orange`, `pineapple`, `strawberry`, `grapes`, `watermelon`, `bread`, `deviled_eggs`, `fish_and_chips`, `filet_mignon`, `dumplings`, `edamame`.
  - Also `yolo_to_nutrition_mapping.json` contains keys that are **not COCO classes** (`french fries` with space instead of COCO's no-match, `hamburger`, `chicken`, `rice`, `cheese`, `eggs`, `salmon`, `steak`, `pasta`, `salad`, `soup`, `dumplings`, `edamame`, `falafel`, `mozzarella`, `beverage`, `plate`) while missing COCO food classes like `cake`/`wine glass` (`cake` is present, `bowl` is mapped to `[]`, `cup` is mapped to `coca_cola`!).

### Portion, Unit & Payload Bugs
- **Portion estimation:** `portion_estimator.h5` does not exist; fallback `area_ratio * 700.0` treats 2D bounding-box pixel area as mass (e.g., a full-frame zoomed-in photo of a samosa or coffee cup becomes **700 g**).
- **Barcode Sodium unit bug (`Analyze.jsx:76`):** OpenFoodFacts `nutriments.sodium_100g` is in **grams**, but is assigned directly to `"Sodium (mg)"` (1,000× under-reported).
- **Zeroed macros on meal log (`Analyze.jsx:158`):** `saveMealToDatabase()` hardcodes `protein: 0, carbs: 0, fat: 0` when `POST`ing analyzed meals to `/api/meals`, corrupting Tracker & Analytics macro totals.
- **Database Search field mismatch (`Database.jsx:55` vs `nutrition_engine.py:161`):** Backend returns `"carb"`, frontend reads `item.carbs || 0` → always logs `0` carbs.
- **UI claims vs reality:** `Home.jsx:18–23` and `app.py:740–741` advertise `"500+ Indian Foods"` and `"7k+ USDA Entries"`, whereas `indian_label_map.json` has 80 classes and `food_nutrition.csv` has 84 rows (`usda_nutrients.csv` has 335).

---

## 5. Security Review

1. **Hardcoded API Key in Source (`api.py:405`):**
   - `GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "AIzaSyAknbSDPFJ40GlKrvvaV7fTIDLQDBMbEoc")` commits a live-format Google API key directly in git (`nutrients_classifier/api.py`). `README.md:24` even instructs users to *"Insert your Gemini API Key in `api.py`"*.
2. **Broken Authentication & Total Lack of User Data Isolation (IDOR):**
   - `/api/auth/login` (`api.py:362–368`) returns `{status, user_id, username}` with **no token, JWT, or session cookie**.
   - `/api/meals` (`POST` L380, `GET` L388) and `/api/chat` (`POST` L414) accept an unauthenticated `user_id` integer in the request body or query string. Any caller can read, log to, or chat over any other user's meal history by changing `user_id`.
3. **Weak Password Hashing (`api.py:343–344`):**
   - `hashlib.sha256(password.encode()).hexdigest()` — unsalted, fast SHA-256 (vulnerable to rainbow tables and GPU brute-force), no minimum password length or complexity checks.
4. **Insecure CORS Configuration (`api.py:82–88`):**
   - `allow_origins=["*"]` combined with `allow_credentials=True` (invalid/dangerous pairing across browsers and overly permissive for production).
5. **No File Upload Validation (`api.py:203–205`):**
   - `/api/analyze` reads the entire uploaded file into memory (`await file.read()`) with no byte size limit, no `Content-Type`/magic-byte verification, and no `Image.MAX_IMAGE_PIXELS`/dimension check (vulnerable to memory exhaustion / decompression bombs).
6. **No Rate Limiting:**
   - Zero rate limiting on `/api/auth/login`, `/api/auth/register`, `/api/analyze` (expensive CPU inference), or `/api/chat` (paid Gemini API calls).
7. **SQL Injection Risk:**
   - Low for current queries: `api.py` uses SQLAlchemy ORM parameterized filters (`models.User.username == user.username`, `models.MealLog.user_id == user_id`).
8. **XSS / HTML Injection in Gradio (`app.py:610–643, 523–562`):**
   - `get_nutrition_db_html(search_term)` interpolates unescaped `search_term` and CSV strings into HTML; `log_meal_entry()` interpolates unescaped user `food_name` into HTML returned to `gr.HTML`.
9. **Prompt Injection in Chat (`api.py:428–436`):**
   - `req.message` and `m.food_name` are concatenated directly into a single prompt string with `system_prompt` (`f"{system_prompt}\n\nUser Question: {req.message}"`) instead of using structured system instructions + user turns, and raw exception strings are returned to the client (`api.py:441`).
10. **Local DB Committed?:** `nutrivision.db` is currently ignored by `.gitignore` (not in `git ls-files`), though present locally with 3 `users` and 179 `meal_logs`.

---

## 6. Deployment Review (Render & Cloud Run)

1. **`render.yaml` Env Var Mismatch:**
   - `render.yaml:11` defines `GEMINI_API_KEY`, but `api.py:405` reads `GOOGLE_API_KEY` (so on Render it would silently fall back to the hardcoded key!).
2. **`render.yaml` Invalid Free-Plan Disk & Dangerous Mount Path:**
   - `render.yaml:9, 19–22` sets `plan: free` **and** attaches a `disk:` — Render's free tier does not support persistent disks. Moreover, `mountPath: /opt/render/project/src` mounts directly over Render's source directory, which would wipe/shadow the deployed code if mounted.
3. **`requirements-render.txt` Dependency Mismatch (`requirements-render.txt:15` vs `api.py:400`):**
   - `requirements-render.txt` installs `google-genai` (the new SDK), whereas `api.py:400` imports `google.generativeai` (the old SDK, missing from both `requirements.txt` and `requirements-render.txt`). Starting `api.py` in a clean container raises `ModuleNotFoundError: No module named 'google.generativeai'`.
4. **`Dockerfile.backend` Build & Runtime Failures:**
   - `Dockerfile.backend:24` runs `COPY models/ ./models/`, which fails in CI/Cloud builds because `models/` is gitignored and absent in a fresh checkout.
   - `Dockerfile.backend:21` runs `COPY data/ ./data/`, which bundles `data/raw/additional_foods/` (278 training images) into the runtime container.
   - `yolov8n.pt` is gitignored and not copied into `Dockerfile.backend`, forcing Ultralytics to attempt a runtime download at container boot (fails in air-gapped environments or slows cold start; also `ultralytics` pulls full `torch` + `opencv-python` unless headless).
   - Runs as `root`, has no `HEALTHCHECK`, and has no `/health` or `/ready` endpoint in `api.py`.
5. **Memory & Cold-Start Constraints (Render Free 512 MB / Cloud Run):**
   - Loading TensorFlow CPU + Keras models (especially if a ~522 MiB classifier were valid!) + PyTorch + Ultralytics YOLOv8n + Pandas synchronously at module import time (`api.py:15–77`) easily exceeds **512 MB RAM** (causing OOM kills on Render Free / small Cloud Run instances) and creates multi-second to tens-of-seconds cold starts before Uvicorn binds `$PORT`.
6. **Ephemeral Disk & SQLite:**
   - `database.py:5` uses `sqlite:///./nutrivision.db`. On Cloud Run or Render free tier, user accounts and meal logs vanish on every redeploy/scale-to-zero, and multi-worker/multi-instance scaling corrupts or splits SQLite state.
7. **`docker-compose.yml` Issues:**
   - `docker-compose.yml:11` injects `OPENAI_API_KEY` (unused) instead of `GOOGLE_API_KEY`.
   - `Dockerfile.frontend` runs `npm run build` without `ARG VITE_API_URL`, baking `http://127.0.0.1:8000` into static assets (works only for local browser hitting localhost, breaks on any remote host).
   - `volumes: - ./nutrivision.db:/app/nutrivision.db` fails if `./nutrivision.db` does not exist yet on host (Docker creates a directory instead of a file).

---

## 7. Code Quality Review

- **Massive Duplication (`api.py` vs `app.py`):** `classify_crop`, `nms_boxes`, `detect_food_regions`, `get_emoji_for_food`, `FOOD_TIPS`, `HEALTHY_ALTERNATIVES`, model loading, and the entire detection loop are copy-pasted between `api.py` (L15–322) and `app.py` (L15–519) — and have already drifted (`indian_classifier` is only in `api.py`, not `app.py` or `predict.py`).
- **Dead Code & Unwired Controls:**
  - `DEBUG_DETAILED` (`api.py:33`, `app.py:31`) is never used.
  - `app.py` UI controls `portion_slider` (L941), `clear_btn` (L944), `detection_mode` (L954), `cuisine_filter` (L955), `bbox_toggle` (L956), `conf_thresh` (L957), `json_btn` (L962) have no `.click`/`.change` handlers wired up.
  - `nutrients_classifier/debug_run.py:26` writes to `os.path.join(os.getcwd(), 'nutrients_classifier', 'outputs')`, creating a nested `nutrients_classifier/nutrients_classifier/outputs/` directory.
  - Overlapping/broken training scripts: `src/train_model.py`, `src/train_simple.py`, `src/finetune_model.py` (failed in `finetune.log` with duplicate layer name `"dense"` and 4D/5D tensor rank error), `src/transfer_learning_finetune.py`, `train_custom_model.py`, `generate_notebook.py`.
  - `src/download_coca_cola.py:25–38` contains a dummy loop that prints `"Downloaded coca_cola_00i.jpg"` without downloading anything before falling back to `bing_image_downloader`.
- **Zero Automated Tests:** No `tests/` directory, no `pytest` suite, and no frontend unit/e2e tests (`frontend/package.json` has no test script).
- **Missing Type Hints, Schemas & Logging:** `api.py` lacks Pydantic response models, mixes route definitions with top-level imports (`L324`, `L338`, `L400`), uses `print()` everywhere instead of `logging`, uses deprecated `datetime.datetime.utcnow()` (`api.py:391, 418`, `models.py:27`), and swallows exceptions with bare `except:` / `except Exception:` (e.g., `api.py:48, 56, 243, 284`, `nutrition_engine.py:135`).
- **Frontend Bugs & Dead UI:**
  - `Blueprints.jsx:32` ("Activate Blueprint") and `Tracker.jsx:99` ("History" button) have no `onClick` handlers.
  - `Tracker.jsx:110–112` omits `"Snack"` meals even though `app.py` supports `"Snack"`.
  - `Analytics.jsx:27–42` keys last 7 days by weekday string (`Mon`, `Tue`), colliding if data spans >7 days, and `new Date(meal.timestamp)` parses naive UTC timestamps from SQLite as local time.
  - Inline pseudo-selector `':hover': { ... }` in React `style={{}}` objects (`Chatbot.jsx:77`, `Database.jsx:91`, `Blueprints.jsx:21`) — React ignores `':hover'` in inline styles.
  - `AuthContext.jsx:11–13` calls `JSON.parse(storedUser)` without `try/catch`, crashing the app if `localStorage` is malformed.

---

## 8. Top 15 Highest-Impact Problems (Ranked)

| Rank | Problem | File & Line Range | Why It Matters | Suggested Fix |
|---|---|---|---|---|
| **1** | **Corrupted primary classifier (`food_classifier_custom.h5`)** | `nutrients_classifier/models/food_classifier_custom.h5` (546.8 MB); `nutrients_classifier/api.py:38–43` | Every byte `>= 0x80` is `U+FFFD` (`\xef\xbf\xbd`); `load_model()` fails silently and sets `classifier = None`, disabling all 101 Food-101 classes. | Re-acquire/retrain the model cleanly, verify HDF5 integrity, convert to ONNX/TFLite, and store via Git LFS / release asset / HF Hub (never text-encoded). |
| **2** | **Hardcoded Google API key in git** | `nutrients_classifier/api.py:403–408` | Secret exposed in repository history; anyone can abuse quota/billing. | Revoke & rotate the key immediately; read strictly from env/secret manager and fail gracefully if unset. |
| **3** | **Broken dependency & env var mismatches break Docker/Render startup** | `nutrients_classifier/requirements-render.txt:15`, `api.py:400`, `render.yaml:11`, `docker-compose.yml:11`, `Dockerfile.backend:24` | `api.py` imports `google.generativeai` (not in `requirements-render.txt`), `render.yaml` sets `GEMINI_API_KEY` instead of `GOOGLE_API_KEY`, and `COPY models/` fails on clean checkouts. | Migrate `api.py` to `google-genai`, unify env var name (`GEMINI_API_KEY`), remove `models/` requirement from Docker build (fetch by version at build/start). |
| **4** | **No auth tokens or user isolation (IDOR) + unsalted SHA-256 passwords** | `nutrients_classifier/api.py:343–399, 414–419` | Any user can read/write any `user_id`'s meals or chat context; passwords are trivially crackable. | Replace SHA-256 with `bcrypt`/`argon2`, issue signed JWTs, and derive `user_id` strictly from the authenticated token. |
| **5** | **Silent wrong-dish & zero-calorie nutrition lookups** | `nutrients_classifier/src/nutrition_engine.py:26–102`; `nutrients_classifier/data/raw/food_nutrition.csv` | `nutrition_mapping.json` is missing, `food_nutrition.csv` has only 84 rows, and `fuzzywuzzy` `>= 60` maps e.g. `macaroni_and_cheese` → `cheesecake`, `grilled_cheese_sandwich` → `dosa`; 36/101 Food-101 and 24/80 Indian classes fail entirely (0 kcal). | Build a verified, normalized IFCT + USDA nutrition table with 100% class coverage check and remove blind low-score fuzzy fallback. |
| **6** | **Broken confidence thresholds & hidden uncertainty** | `nutrients_classifier/api.py:34–36, 123, 135, 186, 212, 260, 264` | `MIN_CLASS_CONF=0.01` compares against 0–100% scores; `classify_crop` accepts 2% probability; `YOLO_MIN_CONF=0.05` is clamped to `0.4`; `detect_food_regions` checks `> 0.5%`; bad guesses are shown as confident facts. | Centralize settings in Pydantic `BaseSettings`, calibrate probabilities (temperature scaling), return top-3 candidates + `confident`/`uncertain`/`unknown` status. |
| **7** | **YOLO branch bypasses food classifiers + area-sorted NMS + 700 g full-image fallback** | `nutrients_classifier/api.py:156, 225–228, 250–258` | Any non-`'meal'` YOLO detection skips the CNNs and maps e.g. `cup` → `coca_cola` or `apple` → `apple_pie`; NMS keeps largest box over highest-conf box; fallback box estimates 700 g. | Use YOLO strictly for localization (or food/non-food gating), always classify crops, sort NMS by confidence, and return realistic portion defaults/ranges. |
| **8** | **Analyzed meals saved with `protein: 0, carbs: 0, fat: 0`** | `nutrients_classifier/frontend/src/pages/Analyze.jsx:148–161` | Every photo-analyzed meal logs zero macros to SQLite, corrupting Tracker and Analytics charts. | Return per-detection macro breakdown from `/api/analyze` and pass actual scaled macros in `saveMealToDatabase()`. |
| **9** | **Barcode sodium off by 1000× & Database search drops carbs** | `Analyze.jsx:76`; `Database.jsx:55` vs `nutrition_engine.py:161` | OpenFoodFacts `sodium_100g` is in grams (mapped directly to mg); `Database.jsx` reads `item.carbs` instead of `item.carb`. | Multiply `sodium_100g * 1000` (or prefer `sodium_serving`/`sodium_100g` unit-checked) and align JSON schema field names with Pydantic + frontend. |
| **10** | **Render & Cloud Run OOM / ephemeral disk / invalid `render.yaml` disk config** | `render.yaml:9–22`; `nutrients_classifier/database.py:5`; `api.py:15–77` | Free Render tier forbids `disk:`, `mountPath` overwrites `/opt/render/project/src`, TF+PyTorch+YOLO exceeds 512 MB RAM, and SQLite loses data on restarts. | Move to Postgres (`DATABASE_URL`), export models to ONNX Runtime (drop TensorFlow in prod), add `/health` & `/ready`, size Cloud Run RAM/workers empirically. |
| **11** | **Unbounded image uploads & wildcard CORS with credentials** | `nutrients_classifier/api.py:82–88, 203–205` | Large uploads / pixel bombs can OOM the server; `allow_origins=["*"]` + `allow_credentials=True` weakens origin isolation. | Enforce max upload size (e.g., 10 MB), verify image magic bytes & max dimensions, and restrict CORS to explicit `FRONTEND_ORIGIN`. |
| **12** | **Duplicated, diverged inference pipeline (`api.py` vs `app.py` vs `predict.py`)** | `nutrients_classifier/api.py:111–271`, `nutrients_classifier/app.py:317–479`, `nutrients_classifier/src/predict.py:59–97` | Bug fixes in one pipeline don't reach the others (`app.py` and `predict.py` don't even load `indian_food_model.h5`). | Extract one shared `src/inference.py` module used by FastAPI and any dev CLI/UI. |
| **13** | **Missing `portion_estimator.h5` & naive pixel-area mass heuristic** | `nutrients_classifier/api.py:45–49, 146–149, 256, 270` | Missing regression model forces `area_ratio * 700g` regardless of camera zoom, food density, or plate size. | Explicitly flag heuristic portions as low-confidence estimates, add typical serving sizes + density table, and allow live gram editing before saving. |
| **14** | **Zero automated tests or evaluation harness** | Entire repository (no `tests/`, no `eval_*`) | No way to detect accuracy regressions, API contract breaks, or nutrition math bugs. | Build `scripts/evaluate.py` baseline + `pytest` unit/API contract suite + frontend tests. |
| **15** | **Tracked raw dataset images in git + un-reproducible training scripts** | `nutrients_classifier/data/raw/additional_foods/` (278 JPGs in git); `src/finetune_model.py`, `finetune.log` | Repo bloat with scraped Bing JPGs while model artifacts aren't versioned; `finetune_model.py` crashes (`finetune.log:68, 85`). | Remove raw scraped images from git history/tracking, fix dataset validation & training pipeline, and version datasets/models cleanly. |

---

## 9. Open Questions

1. **Original `food_classifier_custom.h5`:** Does an uncorrupted copy of `food_classifier_custom.h5` (or the Colab checkpoint from `Indian_Food_Nutrients_Classifier_Enhanced.ipynb`) exist locally or in Google Drive? Its corrupted header prevents verifying whether the intended production weights were a 101-class Food-101 model, a 181-class combined model, or `EfficientNetB0` vs `train_model.py`'s custom ResNet+SE CNN.
2. **Provenance of `food_nutrition.csv`:** `src/download_datasets.py:113–140` builds `food_nutrition.csv` with only 5 columns (`Food, Calories, Protein, Fat, Carbs, Fiber`) from `usda_nutrients.csv`, whereas the committed `data/raw/food_nutrition.csv` has 11 columns (`food, calories, protein, carbs, fat, fiber, sugar, sodium, vitamin_c, calcium, iron`) and 84 Indian/Western dishes. Where were those 84 rows sourced from, and have their per-100g numbers been verified against IFCT/USDA?
3. **Evaluation baseline data:** Which specific Indian and mixed-plate dishes should be prioritized in `eval_data/` to match real target users?
4. **Google API key rotation:** Has the hardcoded `GOOGLE_API_KEY` in `nutrients_classifier/api.py:405` already been pushed to the public `kart-alt/diet-classifier` GitHub repo (commit `e450b0f` / `d5ebe6e`) and does it need immediate revocation in Google AI Studio / GCP?
5. **Gradio (`app.py`) fate:** Should `nutrients_classifier/app.py` be kept as a dev tool calling a shared inference module, or removed in favor of the React + FastAPI app?
