import numpy as np
import tensorflow as tf
import requests
import json
import traceback
import pandas as pd
import os
import pickle # Wajib import pickle
from flask import Flask, request, jsonify
from flask_cors import CORS

# ==========================================
# 1. KONFIGURASI
# ==========================================
MODEL_PATH = "saved_model.keras" 
PICKLE_PATH = "label_encoder.pkl" # Pastikan file ini ada di folder yang sama
MAX_LEN = 173 
APP_PORT = 5000

# Konfigurasi AI
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:1b"

# Batas Keyakinan (Threshold)
# Jika keyakinan < 60%, anggap bukan obat (Data tidak ditemukan)
CONFIDENCE_THRESHOLD = 0.40

app = Flask(__name__)
CORS(app)

# ==========================================
# 2. VARIABEL GLOBAL
# ==========================================
tf_model = None
LABELS = [] 

# ==========================================
# 3. FUNGSI LOAD LABEL (MENGGUNAKAN PICKLE)
# ==========================================
def load_labels_from_pickle():
    global LABELS
    print("📂 Membaca label dari file pickle...")
    
    # Cek apakah file ada
    if not os.path.exists(PICKLE_PATH):
        print(f"❌ ERROR: File '{PICKLE_PATH}' tidak ditemukan!")
        return

    try:
        with open(PICKLE_PATH, "rb") as f:
            # Load object LabelEncoder
            label_encoder = pickle.load(f)
        
        # Ambil daftar kelas dari dalam encoder
        # NOTE: Atribut .classes_ hanya ada jika install scikit-learn
        LABELS = label_encoder.classes_.tolist()
        
        print(f"✅ Label berhasil dimuat ({len(LABELS)} kelas)")
        print(f"   Sample: {LABELS[:3]} ...")
        
    except ModuleNotFoundError:
        print("❌ ERROR LIBRARY: Modul 'sklearn' tidak ditemukan.")
        print("👉 SOLUSI: Jalankan perintah 'pip install scikit-learn' di terminal.")
    except Exception as e:
        print(f"❌ Gagal memuat label dari Pickle: {e}")
        LABELS = []

# ==========================================
# 4. FUNGSI LOAD MODEL & RESOURCE
# ==========================================
def load_resources_on_startup():
    global tf_model
    
    # 1. Load Label (Pickle)
    load_labels_from_pickle()
    
    # 2. Load Model Keras
    print("⏳ Sedang memuat model TensorFlow...")
    try:
        if not os.path.exists(MODEL_PATH):
            print(f"❌ ERROR: File model '{MODEL_PATH}' tidak ditemukan!")
            return

        tf_model = tf.keras.models.load_model(MODEL_PATH)
        # Warmup
        dummy_input = np.zeros((1, MAX_LEN))
        tf_model.predict(dummy_input, verbose=0)
        print("✅ Model TensorFlow siap!")
    except Exception as e:
        print(f"❌ MODEL LOADING GAGAL: {e}")

# ==========================================
# 5. PREPROCESSING
# ==========================================

CHAR_TO_INT =  {'#': 1, '(': 2, ')': 3, '+': 4, '-': 5, '.': 6, '/': 7, '1': 8, '2': 9, '3': 10, '4': 11, '5': 12, '=': 13, '@': 14, 'B': 15, 'C': 16, 'F': 17, 'H': 18, 'I': 19, 'N': 20, 'O': 21, 'P': 22, 'S': 23, '[': 24, '\\': 25, ']': 26, 'a': 27, 'c': 28, 'l': 29, 'n': 30, 'o': 31, 'r': 32, 's': 33}


def preprocess_text(text: str):
    lower_text = text.lower()
    sequence = []
    for char in lower_text:
        number = CHAR_TO_INT.get(char, 0)
        if number > 0:
            sequence.append(number)

    padded = np.zeros(MAX_LEN, dtype=np.int32)
    seq_len = min(len(sequence), MAX_LEN)
    padded[:seq_len] = sequence[:seq_len]

    print(f"🔠 Preprocessing '{text}' -> {padded[:10]}...")

    return padded

# ==========================================
# 6. OLLAMA HELPER
# ==========================================
def get_ollama_explanation(keyword, category):
    prompt = f"""
    Anda adalah asisten apoteker Indonesia. 
    Tugas: Jelaskan secara singkat tentang obat ini.
    
    FORMAT JSON WAJIB:
    {{
        "summary": "Penjelasan fungsi obat...",
        "suggestion": "Saran penggunaan..."
    }}

    INPUT:
    Nama: {keyword}
    Kategori: {category}
    
    OUTPUT (JSON Bahasa Indonesia):
    """
    
    try:
        data = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json", 
            "options": {"temperature": 0.1}
        }
        res = requests.post(OLLAMA_URL, json=data).json()
        return json.loads(res.get("response", "{}"))
    except Exception as e:
        print(f"Error Ollama: {e}")
        return {"summary": "Info tidak tersedia", "suggestion": ""}

# ==========================================
# 7. ENDPOINT UTAMA
# ==========================================
@app.route('/api/search', methods=['POST'])
def api_search():
    # Cek Kesiapan Server
    if tf_model is None:
        return jsonify({"status": "error", "message": "Model TensorFlow belum siap."}), 503
    if not LABELS:
        return jsonify({"status": "error", "message": "Label Encoder belum siap."}), 503

    data = request.get_json()
    keyword = data.get('keyword', '')
    keyword = keyword.strip().replace('\n', ' ').replace('\r', '')

    if not keyword:
        return jsonify({"status": "error", "message": "Keyword kosong"}), 400

    try:
        # 1. Prediksi
        input_tensor = np.expand_dims(preprocess_text(keyword), axis=0)
        predictions = tf_model.predict(input_tensor, verbose=0)
        
        pred_index = np.argmax(predictions[0])
        confidence = float(predictions[0][pred_index])
        
        # --- FILTER THRESHOLD (Cek Validitas) ---
        # Jika keyakinan rendah (< 60%), anggap data tidak valid/bukan obat
        if confidence < CONFIDENCE_THRESHOLD:
            print(f"⛔ Rejected: '{keyword}' (Confidence: {confidence:.2f})")
            return jsonify({
                "status": "not_found",
                "keyword": keyword,
                "message": "Data tidak ditemukan atau bukan obat yang dikenali",
                "confidence_score": round(confidence * 100, 2)
            }), 200

        # Jika lolos filter, ambil nama kategori dari encoder
        if pred_index < len(LABELS):
            predicted_category = LABELS[pred_index]
        else:
            predicted_category = "Unknown"

        # 2. Penjelasan AI
        ai_info = get_ollama_explanation(keyword, predicted_category)

        return jsonify({
            "status": "success",
            "keyword": keyword,
            "classification": {
                "category": predicted_category,
                "confidence": round(confidence * 100, 2)
            },
            "enrichment": ai_info
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500

# ==========================================
# MAIN
# ==========================================
if __name__ == '__main__':
    load_resources_on_startup()
    app.run(port=APP_PORT, debug=True)