from collections import deque
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import uvicorn

app = FastAPI(title="ADAPT-V Machine Learning API")

# --- 1. Konfigurasi Path Model & Optimal Threshold ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_gradient_boosting.pkl" 

BEST_THRESHOLD = 0.6906

model = None
model_error_msg = ""

try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File tidak ditemukan di path: {MODEL_PATH}")
        
    model = joblib.load(MODEL_PATH)
    print(f"[SUCCESS] Model berhasil dimuat dari: {MODEL_PATH}")
except Exception as e:
    model_error_msg = str(e)
    print(f"[ERROR] Gagal memuat model: {model_error_msg}")


# --- 2. Buffer Sliding Window ---
sensor_buffer = deque(maxlen=60)
w_short = 5
w_mid = 15
w_long = 30


# --- 3. Fungsi Rekayasa Fitur ---
def create_ultra_features(df):
    group = df.copy()

    # 1. Normalisasi Baseline
    group['HR_baseline'] = group['HR'].expanding(min_periods=1).mean()
    group['HR_relative'] = group['HR'] - group['HR_baseline']

    # 2. HRV Proxy
    group['HR_CV'] = group['HR'].rolling(w_long, min_periods=1).std() / (
        group['HR'].rolling(w_long, min_periods=1).mean() + 1e-5
    )

    # 3. Vektor Gerak
    group['Acc_Mag'] = np.sqrt(
        group['X'] ** 2 + group['Y'] ** 2 + group['Z'] ** 2
    )
    group['Acc_Energy_short'] = (
        (group['Acc_Mag'] ** 2).rolling(w_short, min_periods=1).mean()
    )
    group['Acc_Mag_std_short'] = (
        group['Acc_Mag'].rolling(w_short, min_periods=1).std().fillna(0)
    )
    group['Acc_Mag_mean_mid'] = (
        group['Acc_Mag'].rolling(w_mid, min_periods=1).mean()
    )

    # 4. Dinamika Jangka Panjang
    group['HR_mean_long'] = group['HR'].rolling(w_long, min_periods=1).mean()
    group['HR_delta_long'] = group['HR'].diff(periods=w_short).fillna(0)

    # 5. Indeks Interaksi & Rasio Intensitas
    group['Stress_Index_Refined'] = group['HR_relative'] / (
        group['Acc_Energy_short'] + 1e-5
    )
    group['Motion_Intensity_Ratio'] = group['Acc_Mag_mean_mid'] / (
        group['Acc_Mag'].rolling(w_long, min_periods=1).mean() + 1e-5
    )

    return group


# --- 4. Schema Data Masuk dari ESP32 ---
class SensorPayload(BaseModel):
    ax: float
    ay: float
    az: float
    heart_rate: float


@app.get("/")
def root():
    if model:
        return {"status": "Server ML HistGradientBoosting Aktif", "model_loaded": True}
    return {"status": "Server Aktif, tapi Model GAGAL dimuat", "error_detail": model_error_msg}


# --- 5. Endpoint Prediksi ---
@app.post("/predict")
async def predict(data: SensorPayload):
    if model is None:
        raise HTTPException(
            status_code=500, 
            detail=f"Model ML gagal dimuat. Penyebab: {model_error_msg}"
        )

    try:
        sensor_buffer.append(
            {"X": data.ax, "Y": data.ay, "Z": data.az, "HR": data.heart_rate}
        )

        df_raw = pd.DataFrame(list(sensor_buffer))
        df_features = create_ultra_features(df_raw)

        feature_cols = [
            'HR_relative',
            'HR_CV',
            'Acc_Energy_short',
            'Acc_Mag_std_short',
            'HR_mean_long',
            'HR_delta_long',
            'Stress_Index_Refined',
            'Motion_Intensity_Ratio',
        ]

        latest_features = df_features[feature_cols].iloc[[-1]]

        prob_challenging = model.predict_proba(latest_features)[0, 1]

        predicted_class = (
            "Challenging"
            if prob_challenging >= BEST_THRESHOLD
            else "Non-Challenging"
        )

        # JSON Response diselaraskan untuk ESP32 & Web/Mobile Client
        return {
            "prediction": predicted_class,                   # DIBUTUHKAN ESP32
            "confidence": round(float(prob_challenging), 4),  # DIBUTUHKAN ESP32
            "class": predicted_class,                        # Kompatibilitas tambahan
            "probability": round(float(prob_challenging), 4),# Kompatibilitas tambahan
            "buffer_length": len(sensor_buffer),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saat proses ML: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)