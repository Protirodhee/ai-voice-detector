import base64
import io
import torch
import torch.nn as nn
import numpy as np
import librosa
from flask import Flask, request, jsonify

# ================= CONFIG =================

API_KEY = "123456"   # baad me change kar dena

# ================= MODEL ==================


class Model(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(40, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)


model = Model()
model.load_state_dict(torch.load("model.pth"))
model.eval()


# ================ FEATURES =================


def extract_features_from_bytes(mp3_bytes):

    audio, sr = librosa.load(
        io.BytesIO(mp3_bytes),
        sr=16000
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    return np.mean(mfcc.T, axis=0)


# ================= SERVER ==================

app = Flask(__name__)


@app.route("/detect", methods=["POST"])
def detect():

    # ---------- API KEY CHECK ----------

    key = request.headers.get("x-api-key")

    if key != API_KEY:
        return jsonify({
            "error": "Invalid API Key"
        }), 401

    # ---------- GET DATA ----------

    data = request.json

    if "audio_base64" not in data:
        return jsonify({
            "error": "audio_base64 missing"
        }), 400

    try:
        audio_bytes = base64.b64decode(
            data["audio_base64"]
        )
    except:
        return jsonify({
            "error": "Invalid base64"
        }), 400

    # ---------- EXTRACT FEATURES ----------

    feat = extract_features_from_bytes(audio_bytes)

    x = torch.tensor(feat).float().unsqueeze(0)

    # ---------- PREDICT ----------

    with torch.no_grad():

        out = model(x)

        prob = torch.softmax(out, dim=1)

        conf = float(prob.max().detach())

        pred = torch.argmax(prob).item()

    # ---------- RESULT ----------

    if pred == 1:
        result = "AI_GENERATED"
    else:
        result = "HUMAN"

    return jsonify({
        "result": result,
        "confidence": round(conf, 3)
    })


# ================= RUN =====================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000
    )
