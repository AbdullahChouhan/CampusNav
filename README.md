# CampusNav: Reproducible Computer Vision & Indoor Navigation MLOps Pipeline

An end-to-end MLOps indoor localization and multi-floor navigation system for **FAST Building F (Floors G, F1, F2, F3)**.

**Team:** Abdullah Chouhan (`23L-0713`) · Muhammad Rahim (`23L-0518`) · Abeeha Zubair (`23L-0880`)

- **Live Deployed Web UI & API (Azure Container Apps):** https://campusnav-app.gentlemoss-6fd13b55.eastasia.azurecontainerapps.io
- **GitHub Repository:** https://github.com/AbdullahChouhan/CampusNav
- **DagsHub / MLflow Tracking:** https://dagshub.com/AbdullahChouhan/CampusNav
- **MLflow Model Registry:** https://dagshub.com/AbdullahChouhan/CampusNav/models
- **Container Image (GHCR):** `ghcr.io/abdullahchouhan/campusnav:latest`
- **Deliverable 2 Report:** [reports/CampusNav_Deliverable2_Report.pdf](reports/CampusNav_Deliverable2_Report.pdf)

---

## System Overview
1. **Data & Training Pipeline (DVC + DagsHub S3 + MLflow):**
   - Extracts face-blurred `224×224` frames from 51 F-Block videos (`1,571` frames across 12 canonical indoor classes).
   - Validates image integrity, labels, and class coverage (`src/data/validate_data.py`).
   - Hybrid leak-free splitting (`src/data/split_data.py`): whole-recording grouping for $\ge 3$-video classes + 2s guard-banded temporal blocks for sparse classes.
   - Trains and compares **HOG + SVM** baseline (`34.1%` test acc) vs. fine-tuned **ResNet-18** (`72.7%` test acc, `0.660` Macro F1, `0.712` Weighted F1).
   - Exports lightweight **ONNX** weights (`src/models/export_onnx.py`) and registers them to DagsHub MLflow (`@staging`).
2. **Production Serving, Routing & UI (`FastAPI` + `ONNX Runtime`):**
   - `GET /` — Interactive CampusNav Web UI (photo upload OR cascading Floor $\rightarrow$ Room start/destination dropdowns, step-by-step Dijkstra directions, visual F-Block floor plan route maps, and live drift monitoring dashboard).
   - `GET /health` — Service health, model metadata, and uptime.
   - `POST /predict` — Visual indoor location classification (Top-3 predictions + latency).
   - `POST /navigate` — End-to-end visual/manual start $\rightarrow$ room destination Dijkstra shortest-path routing with rendered floor plans.
   - `GET /metrics` — Prometheus scrape endpoint.
   - `GET /monitoring/summary` & `POST /monitoring/trigger-retrain` — Real-time PSI prediction drift, brightness z-score shift, confidence monitoring, and GitHub Actions retraining hook.
3. **Containerization & Observability (`Docker` + `Docker Compose` + `Prometheus` + `Grafana`):**
   - Single-command stack with pre-provisioned Grafana monitoring dashboard.
4. **CI/CD Automation (`.github/workflows/`):**
   - `ci.yml`: Ruff linting $\rightarrow$ Pytest suite $\rightarrow$ Docker build & push to GHCR.
   - `retrain.yml`: Automated retraining workflow triggered via GitHub Actions dispatch / drift hook.

---

## Quickstart

### Run the Full Production Stack Locally (Single Command)
```powershell
docker compose up --build
```
- **Web UI & Swagger API Docs:** http://localhost:8000 (Swagger at http://localhost:8000/docs)
- **Prometheus:** http://localhost:9090
- **Grafana Dashboard:** http://localhost:3000 (auto-provisioned `CampusNav — API & ML Drift Monitoring`, login `admin` / `campusnav`)

### Run Training Pipeline (Phase 1)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
dvc pull
dvc repro
python -m src.models.export_onnx --register
```

### Run Tests & Linter
```powershell
ruff check src/ tests/ --select E9,F63,F7,F82,F401
pytest -v
```
