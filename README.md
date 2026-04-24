# 🫁 Lung Disease AI — Deep Learning Diagnosis System

AI-Powered Chest X-Ray Diagnosis with Explainable Grad-CAM Heatmaps.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet101-orange?logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit)

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 **ResNet-101 Model** | Deep learning classification across 5 lung conditions |
| 🔥 **Lung-Masked Grad-CAM** | Explainable AI heatmaps restricted to lung regions only |
| 🎨 **Glassmorphism UI** | Futuristic animated gradient design with dark theme |
| 🤖 **Medical Chatbot** | Rule-based instant Q&A about lung diseases & symptoms |
| 📄 **PDF Reports** | Hospital-grade downloadable diagnostic reports |
| 📊 **Dashboard Analytics** | Real-time scan history and disease tracking |

## 🏥 Detectable Conditions

- 🦠 **COVID-19** — Viral pneumonia with ground-glass opacities
- ✅ **Normal** — Healthy, clear lung fields
- 🔥 **Pneumonia** — Bacterial/viral lung infection
- 💨 **Pneumothorax** — Collapsed lung (air leak)
- 🫁 **Tuberculosis** — Chronic mycobacterial infection

---

## 🚀 Quick Start (VS Code)

### 1. Open the project in VS Code

```
File → Open Folder → Select "Lung_Disease_Detection_System"
```

### 2. Create & activate a virtual environment

Open the VS Code terminal (`Ctrl + ~`) and run:

```bash
# Create virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Place the model file

Ensure `resnet101_lung_model_320.pth` is in the project root directory.

### 5. Run the application

```bash
streamlit run main.py
```

The app will open at **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
Lung_Disease_Detection_System/
│
├── main.py                    # Main Streamlit application entry point
├── requirements.txt           # Python dependencies
├── resnet101_lung_model_320.pth  # Trained model weights (~170MB)
├── README.md                  # This file
├── .gitignore                 # Git ignore rules
│
├── src/                       # Source modules
│   ├── __init__.py            # Package initializer
│   ├── model_engine.py        # Model loading, CLAHE, prediction, Grad-CAM
│   ├── ui_components.py       # Glassmorphism CSS + UI rendering functions
│   ├── chatbot.py             # Rule-based medical chatbot
│   └── report_generator.py    # Professional PDF report generator
│
└── assets/                    # (Optional) Static assets
```

---

## 🛠 Tech Stack

- **Framework**: Streamlit
- **Deep Learning**: PyTorch (ResNet-101 with Transfer Learning)
- **Image Processing**: OpenCV, PIL, CLAHE
- **Explainability**: Grad-CAM with lung segmentation masking
- **PDF Generation**: FPDF
- **Chatbot**: Rule-based knowledge engine (no external API needed)

---

## ⚕️ Disclaimer

> This AI system is designed for **educational and screening purposes only**.
> All results should be validated by qualified medical professionals.
> Do not use this system for clinical decision-making without physician oversight.
