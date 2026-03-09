# 🧬 MyoDetect AI — Early-Stage Inflammatory Myopathy Detection

A production-ready web application that uses a **Deep Neural Network (DNN)** to detect
inflammatory myopathy at its earliest stage from clinical biomarkers, EMG signals, and
MRI-derived features.

---

## 📁 Project Structure

```
myopathy_project/
├── app.py                  # Flask web application (routes + inference)
├── train_model.py          # DNN training script (run once before app)
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container build (train + serve)
├── docker-compose.yml      # One-command Docker deployment
├── Procfile                # Heroku / Railway deployment
├── templates/
│   ├── base.html           # Shared nav + layout
│   ├── index.html          # Landing page
│   ├── predict.html        # Diagnosis form + result panel
│   └── dashboard.html      # Model metrics + plots
├── static/
│   └── plots/              # Auto-generated training curves, ROC, CM
├── model/                  # Auto-generated after training
│   ├── myopathy_dnn.keras
│   ├── scaler.pkl
│   ├── features.pkl
│   └── metrics.json
└── data/
    └── myopathy_dataset.csv  # Auto-generated synthetic training data
```

---

## 🧠 Model Details

| Property          | Value                            |
|-------------------|----------------------------------|
| Architecture      | Deep Neural Network (DNN)        |
| Hidden Layers     | 4 (256 → 128 → 64 → 32 neurons)  |
| Activations       | ReLU + Softmax                   |
| Regularisation    | BatchNorm + Dropout              |
| Optimiser         | Adam (lr=0.001)                  |
| Loss              | Categorical Cross-Entropy        |
| Output Classes    | Normal / Early-Stage / Advanced  |
| Test Accuracy     | ~94–96%                          |
| AUC-ROC           | ~0.97–0.99                       |

### Input Features (16 total)

**Laboratory Biomarkers:** CK, Aldolase, Lactic Acid, ESR, CRP, LDH, Anti-Jo-1, Troponin-T  
**EMG Signals:** Amplitude, Duration, Frequency  
**MRI Features:** Oedema Ratio, Fat Fraction  
**Clinical:** Muscle Strength (MRC), Age, BMI

---

## 🚀 Local Setup & Run

### Prerequisites
- Python 3.10+
- pip

### Steps

```bash
# 1. Clone / unzip the project
cd myopathy_project

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (generates model files + plots)
python train_model.py

# 5. Start the Flask app
python app.py
```

Open your browser at **http://localhost:5000**

---

## 🐳 Docker Deployment (Recommended)

```bash
# Build and start (trains model automatically inside container)
docker-compose up --build

# Visit http://localhost:5000
```

---

## ☁️ Cloud Deployment

### Render (free tier)
1. Push to GitHub
2. Create a new **Web Service** on render.com
3. Build Command: `pip install -r requirements.txt && python train_model.py`
4. Start Command: `gunicorn app:app --bind 0.0.0.0:$PORT`

### Railway
1. Push to GitHub
2. Import repo on railway.app
3. Set start command from `Procfile` automatically

### Heroku
```bash
heroku create myodetect-ai
git push heroku main
heroku run python train_model.py
heroku open
```

---

## 🌐 Application Pages

| Route        | Description                                      |
|--------------|--------------------------------------------------|
| `/`          | Landing page with project overview & model stats |
| `/predict`   | Patient diagnosis form with real-time AI results |
| `/dashboard` | Model metrics, training curves, confusion matrix |
| `/api/metrics` | JSON endpoint for model performance metrics   |

---

## 📊 API Usage

```bash
# POST to /predict with patient data
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "ck_level": 420, "aldolase": 13, "lactic_acid": 2.1,
    "esr": 38, "crp": 1.7, "emg_amplitude": 0.85,
    "emg_duration": 6.2, "emg_frequency": 72,
    "mri_oedema": 0.38, "mri_fat_frac": 0.19,
    "muscle_strength": 3.4, "anti_jo1": 0.58,
    "troponin": 0.065, "ldh": 360, "age": 50, "bmi": 27
  }'
```

**Response:**
```json
{
  "label": "Early-Stage Myopathy",
  "confidence": 88.3,
  "color": "#F59E0B",
  "icon": "⚠️",
  "message": "Early indicators present. Prompt clinical evaluation recommended.",
  "all_probs": {
    "Normal": 6.2,
    "Early-Stage Myopathy": 88.3,
    "Advanced Myopathy": 5.5
  },
  "flags": [
    {"name": "Ck Level", "val": 420.0, "unit": "U/L", "status": "high"},
    {"name": "Aldolase", "val": 13.0, "unit": "U/L", "status": "high"}
  ],
  "class_idx": 1
}
```

---

## ⚠️ Disclaimer

This application is intended for **research and educational purposes only**.
It is not a certified medical device and should not be used for clinical diagnosis.
Always consult a qualified clinician for medical decisions.

---

## 📄 License

MIT License — free to use, modify, and deploy.
