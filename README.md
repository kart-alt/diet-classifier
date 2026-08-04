# 🌿 NutriVision AI — Intelligent Food & Dietary Classifier

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.x-61DAFB.svg)](https://reactjs.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00.svg)](https://www.tensorflow.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF.svg)](https://docs.ultralytics.com/)
[![Gemini AI](https://img.shields.io/badge/Google%20AI-Gemini%202.5%20Flash-8E44AD.svg)](https://ai.google.dev/)
[![Docker](https://img.shields.io/badge/Docker-Supported-2496ED.svg)](https://www.docker.com/)

**NutriVision AI** (also known as `diet-classifier`) is an end-to-end, AI-powered computer vision and dietary tracking platform. It automatically analyzes photos of meals, identifies food items (including global and regional Indian cuisine), calculates portion sizes, retrieves complete macro/micronutrient profiles, and provides intelligent personalized dietary guidance via Google Gemini LLM.

---

## ✨ Key Features

### 📸 Computer Vision & Multi-Food Detection
- **Food Recognition Engine:** Custom-trained **EfficientNetB0** CNN model trained on **Food-101** and extended with **Indian Food datasets** (80+ regional dishes, 4,000+ images).
- **Bounding Box Object Detection:** Powered by **Ultralytics YOLOv8n** to pinpoint multiple items on a single plate and estimate portion volumes automatically.

### 🤖 Gemini-Powered AI Nutritionist
- Integrated interactive floating chat assistant powered by **Google Gemini 2.5 Flash**.
- Reads user-specific meal history, SQLite logs, and daily nutrient intakes to provide context-aware, personalized health advice.

### 📱 Barcode Scanning & Live USDA Database
- **OpenFoodFacts Barcode Scanner:** Real-time web camera scanner built with `react-webcam` and `html5-qrcode` to scan packaged products instantly.
- **USDA Nutrient Database:** Lightning-fast backend processing querying a 7,000+ item USDA nutrient database for accurate fallback matching.

### 📊 Interactive Analytics Dashboard
- Modern **Glassmorphism UI** built with React, Vite, and Lucide Icons.
- Real-time animated visualizations via `recharts` to monitor 7-day rolling macro distributions (Calories, Protein, Carbs, Fats, Fiber).

### 🔐 Multi-User Support & Authentication
- User signup/login with secure password hashing (`passlib` + `bcrypt`).
- Persistent user sessions with protected routing and isolated meal history logs.

---

## 🛠️ Technology Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Frontend** | React 18, Vite, React Router DOM, Recharts, Lucide React, HTML5-QRCode, Vanilla Glassmorphism CSS |
| **Backend** | Python 3.10, FastAPI, Uvicorn, SQLAlchemy, SQLite, Pandas, Streamlit (`app.py`) |
| **AI / Computer Vision** | TensorFlow / Keras, OpenCV, Ultralytics YOLOv8, Google Generative AI (`google-generativeai`) |
| **Deployment & DevOps** | Docker, Docker Compose, Nginx, Render Blueprint (`render.yaml`) |

---

## 📁 Repository Directory Structure

```text
diet-classifier/
├── README.md                                   # Root project documentation
├── render.yaml                                 # Render Cloud multi-service deployment blueprint
├── generate_notebook.py                        # Generator script for Colab training notebooks
├── Indian_Food_Nutrients_Classifier_Enhanced.ipynb # Fine-tuning notebook for EfficientNetB0
└── nutrients_classifier/                       # Core full-stack application root
    ├── api.py                                  # FastAPI REST API endpoints
    ├── app.py                                  # Streamlit UI application alternative
    ├── database.py                             # SQLAlchemy database engine setup
    ├── models.py                               # Database schemas & ORM models
    ├── train_custom_model.py                   # CLI script for model training
    ├── requirements.txt                        # Local Python dependencies
    ├── requirements-render.txt                 # Optimized Cloud deployment dependencies
    ├── FINETUNING_GUIDE.md                     # Comprehensive model fine-tuning documentation
    ├── Dockerfile.backend                      # Backend Docker build instructions
    ├── Dockerfile.frontend                     # Frontend Docker build instructions
    ├── docker-compose.yml                      # Container orchestration configuration
    ├── src/                                    # ML helper modules & nutrient calculators
    │   ├── finetune_model.py                   # Transfer learning fine-tuning logic
    │   ├── nutrition_engine.py                 # USDA lookup & macro math engine
    │   ├── predict.py                          # Image classification inference pipeline
    │   └── preprocess.py                       # Image augmentation & preprocessing
    └── frontend/                               # React single-page application
        ├── src/                                # React components, pages, & styling
        ├── package.json                        # Frontend NPM dependencies
        └── vite.config.js                      # Vite build configuration
```

---

## 🚀 Quick Start Guide

### Option 1: Running Locally (Development)

#### 1. Backend Setup (FastAPI)
```bash
cd nutrients_classifier

# Create & activate a virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set Environment Variables
export GEMINI_API_KEY="your_gemini_api_key_here"  # Windows PowerShell: $env:GEMINI_API_KEY="your_key"

# Run FastAPI backend server
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```
*Backend API docs available at:* `http://localhost:8000/docs`

#### 2. Frontend Setup (React + Vite)
```bash
cd nutrients_classifier/frontend

# Install node dependencies
npm install

# Start Vite dev server
npm run dev
```
*Frontend app available at:* `http://localhost:5173`

---

### Option 2: Docker Compose (Containerized)

To build and run both frontend and backend in isolated Docker containers:

```bash
cd nutrients_classifier

# Launch via Docker Compose
docker-compose up --build
```
- **Frontend App:** `http://localhost:80`
- **Backend API:** `http://localhost:8000`

---

### Option 3: Deploying to Render Cloud

The repository includes a ready-to-use [`render.yaml`](file:///c:/Users/USER/Desktop/Diet/diet-classifier/render.yaml) blueprint for one-click deployment:

1. Connect your GitHub repository to [Render](https://render.com/).
2. Select **Blueprints** and point to `render.yaml`.
3. Provide environment variables when prompted:
   - `GEMINI_API_KEY`: Your Google Gemini API Key.
   - `VITE_API_URL`: Your deployed backend service URL (e.g., `https://nutrivision-backend.onrender.com`).

---

## 🏋️ Model Fine-Tuning & Custom Training

To train or fine-tune the vision model on your own dataset:

1. **Colab Notebook:** Run `Indian_Food_Nutrients_Classifier_Enhanced.ipynb` or generate a fresh notebook with `python generate_notebook.py`.
2. **Local Fine-Tuning Script:**
   ```bash
   cd nutrients_classifier
   python train_custom_model.py --epochs 15 --batch-size 32
   ```
3. Read [`FINETUNING_GUIDE.md`](file:///c:/Users/USER/Desktop/Diet/diet-classifier/nutrients_classifier/FINETUNING_GUIDE.md) for step-by-step instructions on dataset preparation, evaluation metrics, and transfer learning hyperparameter tuning.

---

## 🔑 Environment Variables

| Variable | Description | Required | Default |
| :--- | :--- | :---: | :---: |
| `GEMINI_API_KEY` | Google Gemini API Key for AI Nutritionist assistant | **Yes** | — |
| `VITE_API_URL` | Frontend API backend base URL | **Yes** (Prod) | `http://localhost:8000` |
| `FORCE_ACCEPT_DETECTIONS` | Bypass minimum detection threshold in backend (`0` or `1`) | No | `0` |
| `MIN_CLASS_CONF` | Minimum classification confidence threshold | No | `0.01` |
| `YOLO_MIN_CONF` | Minimum YOLO object detection confidence threshold | No | `0.05` |

---

## 📄 License

This project is licensed under the MIT License — see the LICENSE file for details.
