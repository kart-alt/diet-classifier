# AGENTS.md — NutriVision AI Engineering Rulebook

Shared rules for all coding agents (Antigravity, Roo Code, Ralph loops) and CodeRabbit reviews on `kart-alt/diet-classifier`. See `AUDIT.md` for baseline architecture and known gaps.

## Project Summary & Folder Map
NutriVision AI is a food-photo nutrition tracker combining YOLOv8n detection, Keras food classifiers (Food-101 + Indian-80), USDA/IFCT/OpenFoodFacts nutrition lookup, meal logging, and a Gemini nutritionist chat.

```text
.
├── AGENTS.md                        # Shared engineering rules (this file)
├── AUDIT.md                         # Read-only baseline technical audit
├── render.yaml                      # Render deployment blueprint
├── docs/                            # Roadmap, sweep logs, architecture docs
├── eval_data/                       # Held-out evaluation images/ + labels.csv
├── eval_results/                    # Timestamped eval JSONs + baseline.json
├── scripts/                         # Evaluation & verification CLI scripts
├── tests/                           # Pytest / unittest suites
└── nutrients_classifier/
    ├── api.py                       # FastAPI backend server
    ├── app.py                       # Legacy Gradio UI (dev/demo only)
    ├── database.py / models.py      # SQLAlchemy DB engine & ORM models
    ├── src/                         # Inference, nutrition_engine, training
    ├── data/                        # processed/ label maps & raw/ CSVs
    ├── models/                      # Local weights (never commit >50 MB)
    ├── frontend/                    # React + Vite SPA
    ├── Dockerfile.backend           # Backend container build
    ├── Dockerfile.frontend          # Frontend Nginx container build
    └── docker-compose.yml           # Local full-stack orchestration
```

## Commands
Run Python commands from repo root (or `nutrients_classifier/` as noted) using `.venv`:
- **Install backend:** `pip install -r nutrients_classifier/requirements-render.txt` (add `pytest ruff black` for dev)
- **Install frontend:** `cd nutrients_classifier/frontend && npm install`
- **Run backend:** `cd nutrients_classifier && uvicorn api:app --reload --host 0.0.0.0 --port 8000`
- **Run frontend:** `cd nutrients_classifier/frontend && npm run dev`
- **Run tests:** `pytest` (or `python -m unittest discover -s tests` if `pytest` is absent)
- **Evaluate pipeline:** `python scripts/evaluate.py --compare`
- **Lint & format (Python):** `ruff check .` and `black --check .` (format with `black .`)
- **Lint (Frontend):** `cd nutrients_classifier/frontend && npm run lint`
- **Build Docker images:** `cd nutrients_classifier && docker-compose build`

## Conventions
- **Python 3.10+:** Mandatory type hints on all new/edited functions and methods.
- **API schemas:** Define explicit Pydantic models for every request and response payload.
- **Formatting & linting:** Follow `black` and `ruff`. Never leave unused imports or dead flags.
- **Logging:** No `print()` in application or library code; use Python's `logging` module with structured context.
- **Frontend:** React functional components with hooks only; strictly one component per file; centralize API calls and `VITE_API_URL` instead of duplicating fetch URLs across pages.
- **Single inference path:** Any remaining dev UI (`app.py` / CLI) must import the same inference module as `api.py` rather than duplicating logic.

## Hard Rules
1. **No secrets or oversized weights in git:** Never commit API keys, `.env` files, databases (`*.db`), or model weight files over 50 MB. Host weights via Git LFS, GitHub Releases, or Hugging Face Hub and fetch by pinned version.
2. **API contract discipline:** Never change an API endpoint path or JSON response shape without updating the React frontend, Pydantic schemas, and contract tests in the same PR.
3. **Test every endpoint & fix:** Every new or modified API endpoint requires automated tests. Never weaken, skip, or delete tests to make a check pass.
4. **Evaluate every model/threshold change:** Run `scripts/evaluate.py` before and after any model, preprocessing, routing, or threshold change and record results.
5. **Centralized config:** All thresholds, model paths, feature flags, and environment variables must live in one Pydantic `Settings` module—never scattered module constants.
6. **Zero fabricated nutrition data:** Never invent macro/micronutrient numbers; unverified entries must be marked `needs_review` with source attribution.

## Definition of Done
A task or PR is done only when:
- All unit, API, and frontend checks/tests pass (`pytest`, `npm run lint`, `npm run build` when applicable).
- `ruff check .` and `black --check .` pass with zero errors.
- `scripts/evaluate.py --compare` is not worse than `eval_results/baseline.json` (once baseline exists).
- Relevant docs (`README.md`, `docs/`, PR checklist) are updated.
- Zero `TODO` / `FIXME` placeholders or debug-only flags remain enabled.

## Safety & Privacy Rules
- **Not medical advice:** All calorie, macro, micro, and AI nutritionist outputs are approximate estimates—never medical diagnoses or clinical prescriptions. Always include clear estimate disclaimers.
- **User data & photos are personal data:** Never log raw user meal images, tokens, passwords, or PII. Strip EXIF/GPS metadata from uploaded photos before storage or external model calls, and strictly isolate data per authenticated user.
