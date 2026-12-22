# AI Text and Deepfake Detection Using ML

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Framework](https://img.shields.io/badge/framework-Flask-lightgrey.svg)](https://flask.palletsprojects.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-194%2F194%20passed-brightgreen.svg)]()

> **A unified offline-capable multimodal forensics platform for detecting AI-generated text and deepfake / synthetic video using hybrid NLP stylometrics and dual-expert spatio-temporal + Vision Transformer video fusion.**

Developed as a Final Year Major Project at the **Department of Information Science & Engineering, Sri Krishna Institute of Technology (SKIT), Bengaluru**.

---

## Key Features

- **Dual-Modal Forensic Analysis:** Single Flask web application supporting raw text analysis and video upload analysis (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, up to `50 MB`).
- **Text Forensics (`text_final_v3.4`, `194,897` features):** Fuses dense `all-MiniLM-L6-v2` sentence embeddings, word/character/multi-character TF-IDF n-grams, and linguistic burstiness features with Platt probability calibration and length-adaptive thresholds.
- **Short-Text Safety Guard:** Inputs with `< 3` words return `INSUFFICIENT_EVIDENCE` rather than producing unreliable guesses.
- **Dual-Expert Video Fusion (`PolicyC_STSeqNet_FaceViT`):**
  - **ST-SeqNet (Epoch 8):** Full-frame spatio-temporal detector (`EfficientNet-B0` + temporal feature differences $\Delta f_t$ + Bidirectional GRU + Temporal Attention over 16 frames, threshold `0.50`).
  - **FaceViT (v12):** Localized facial manipulation detector (`YuNet` 5-point face alignment + `ViT-Base Patch16-224` over 8 frames, threshold `0.475`).
  - **Decisive Specialist Routing:** Routes faceless clips via `ST-SeqNet`, strong facial deepfakes via `FaceViT`, and resolves full-frame vs. facial conflicts using a balanced `0.50 / 0.50` blend (while preserving frozen `Policy C` abstention via `mode="policy_c"`).
- **Clean Video Verdict UI & Upload Protection:** Displays decisive **Human-Generated** / **AI-Generated** verdicts, Real/Fake percentage ratio bars, and plain-English reasoning; enforces a `50 MB` limit (`HTTP 413` JSON) and deletes temporary files in `finally:`.
- **Offline Execution:** Enforces `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` with SHA-256 checkpoint verification.

---

## System Architecture

```text
                       ┌──────────────────────────────────────────┐
                       │      Web Frontend (templates/index.html) │
                       │  HTML5 + CSS3 + Vanilla JS (app.js)      │
                       │  - 50 MB client guard & localStorage     │
                       │  - Verdict + Percentage Ratio + Reason   │
                       └────────────────────┬─────────────────────┘
                                            │ HTTP / JSON / Multipart
                                            ▼
                       ┌──────────────────────────────────────────┐
                       │       Flask REST Backend (app.py)        │
                       │  - Offline Mode (HF_HUB_OFFLINE=1)       │
                       │  - JSON 413 guard (50 MB max)            │
                       │  - Temp file cleanup in finally: block   │
                       └───┬──────────────────────────────────┬───┘
                           │                                  │
              POST /api/analyze/text             POST /api/analyze/video
                           │                                  │
                           ▼                                  ▼
┌──────────────────────────────────────┐   ┌──────────────────────────────────────────┐
│   Text Forensics (predict_text_final)│   │   Video Fusion (src/predict_video_fusion)  │
│   Model: text_final_v3.4             │   │   Engine: PolicyC_STSeqNet_FaceViT         │
│                                      │   │                                          │
│ - < 3 words -> INSUFFICIENT_EVIDENCE │   │ ┌──────────────────┐ ┌─────────────────┐ │
│ - MiniLM-L6-v2 (384-d)               │   │ │ ST-SeqNet (E8)   │ │ FaceViT (v12)   │ │
│ - Word + Char + Multi-Char TF-IDF    │   │ │ 16 Full Frames   │ │ 8 Face Crops    │ │
│ - Linguistic Burstiness & Scaler     │   │ │ EfficientNet-B0  │ │ YuNet 5-pt      │ │
│ -> 194,897-d + Platt Calibration     │   │ │ + Δf_t + BiGRU   │ │ ViT-Base P16    │ │
│ -> Length-Adaptive Thresholds        │   │ │ + Temporal Attn  │ │ Thresh: 0.475   │ │
└──────────────────────────────────────┘   │ │ Thresh: 0.50     │ └────────┬────────┘ │
                                           │ └────────┬─────────┘          │          │
                                           │          └──────────┬─────────┘          │
                                           │                     ▼                    │
                                           │   ┌──────────────────────────────────┐   │
                                           │   │ Specialist Router (Policy C +    │   │
                                           │   │ Decisive Case C 0.50/0.50 Blend) │   │
                                           │   └──────────────────────────────────┘   │
                                           └──────────────────────────────────────────┘
```

---

## Verified Benchmarks

| Pipeline | Evaluation Scope | Accuracy | ROC-AUC | Key Metrics |
| :--- | :--- | :---: | :---: | :--- |
| **Text Forensics (`text_final_v3.4`)** | Held-out multi-domain text benchmark | **89.26%** | **0.9614** | `194,897` features; `~15–30 ms` CPU latency |
| **ST-SeqNet (Epoch 8)** | Independent $N=200$ video test | **82.00%** | **0.8603** | Full-frame 16-frame spatio-temporal model |
| **Policy C Specialist Fusion** | Independent $N=200$ video test | **83.14%** *(decided)* | **0.8603** | **91.30%** specificity, **88.06%** precision |
| **FaceViT (v12)** | Celeb-DF v2 validation | — | **0.8331** | Calibrated facial threshold `0.475` |

---

## Setup & Quick Start (Windows)

```powershell
git clone https://github.com/PAVAN-9912/AI-Text-and-Deepfake-Detection-Using-ML.git
cd AI-Text-and-Deepfake-Detection-Using-ML
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

Start the Flask server:
```powershell
.\venv\Scripts\python.exe app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## Automated Verification

```powershell
.\venv\Scripts\python.exe src\test_api_integration.py   # 87 / 87 checks passed (100.0%)
.\venv\Scripts\python.exe src\test_end_to_end.py        # 107 / 107 checks passed (100.0%)
```

---

## Project Directory Structure

```text
AI_Content_Detection/
├── app.py                                      # Flask REST API & model lifecycle
├── predict_text_final.py                       # Text Forensics v3.4 inference pipeline
├── requirements.txt                            # Python dependencies
├── README.md                                   # Project overview & setup
├── FINAL_PROJECT_REPORT.md                     # Detailed final-year report
├── DEMO_GUIDE.md                               # Live demonstration walkthrough
├── DEMO_TEST_CASES.md                          # QA test execution matrix
├── PRESENTATION_SCRIPT.md                      # Viva & presentation script
├── docs/                                       # API, architecture, setup, testing docs
├── models/
│   ├── face_detector/face_detection_yunet.onnx # YuNet 5-point face detector
│   └── text_final/                             # Text v3.4 vectorizers, scaler, classifier
├── experiments/
│   ├── phase7f_4/checkpoints/                  # Frozen ST-SeqNet Epoch 8 checkpoint
│   └── v12_vit/checkpoints/                    # Frozen FaceViT v12 checkpoint
├── src/
│   ├── detection_engine.py                     # Unified verdict & evidence schema
│   ├── text_forensics.py                       # Linguistic forensic signal extractor
│   ├── video_forensics.py                      # Video forensic signal extractor
│   ├── predict_video_fusion.py                 # Dual-expert Policy C / decisive router
│   ├── predict_video_vit.py                    # FaceViT + YuNet facial detector
│   ├── test_api_integration.py                 # Flask API integration suite (87 checks)
│   ├── test_end_to_end.py                      # End-to-end verification suite (107 checks)
│   └── experimental/
│       ├── phase6_4_staging/                   # Frozen Policy C router & config
│       └── phase7f/                            # STSeqNet model & 16-frame preprocessor
├── templates/
│   └── index.html                              # Web dashboard & detection UI
└── static/
    ├── css/style.css                           # Dark forensic UI styles
    └── js/app.js                               # Frontend state, guards & rendering
```

---

## Known Limitations

- **Photorealistic Scope:** Video models are trained on photorealistic face-swaps (`Celeb-DF`) and `VidProM`-era diffusion clips; stylized 3D animation and unseen 2025–2026 video generators can fall outside the learned distribution.
- **Social-Media Recompression:** Heavy H.264 recompression or vertical `9:16` framing can elevate full-frame `ST-SeqNet` scores on genuine clips.
- **CPU Inference Latency:** Typical video inference takes ~`1.0–2.5s` on CPU-only hardware (`torch 2.13.0+cpu`).

---

## Project Team & Attribution

**Project Title:** AI Text and Deepfake Detection Using ML  
**Institution:** Sri Krishna Institute of Technology (SKIT), Bengaluru  
**Department:** Department of Information Science & Engineering  

- **PAVAN S** (`1KT23IS034`)
- **DEEKSHITH S D** (`1KT23IS020`)
- **RISHI G P** (`1KT23IS045`)
- **SANTHOSH R** (`1KT23IS049`)

**Project Guide:** Mrs. Ragini Krishna, Assistant Professor, Department of ISE, SKIT Bengaluru  

---

## License
Licensed under the MIT License — see [LICENSE](LICENSE).
