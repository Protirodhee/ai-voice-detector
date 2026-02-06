from flask import Flask, request, jsonify
import base64
import uuid
import os

from predict import predict


app = Flask(__name__)

# Simple API Key
API_KEY = "MY_SECRET_KEY_123"


@app.route("/detect", methods=["POST"])
def detect():

    key = request.headers.get("x-api-key")

    if key != API_KEY:
        return jsonify({"error":"Invalid API Key"}), 401


    data = request.json

    if "audio" not in data:
        return jsonify({"error":"No audio provided"}), 400


    # Decode base64
    audio_base64 = data["audio"]

    audio_bytes = base64.b64decode(audio_base64)

    # Save temp file
    fname = f"temp_{uuid.uuid4().hex}.mp3"

    with open(fname,"wb") as f:
        f.write(audio_bytes)


    # Predict
    result, conf = predict(fname)


    # Delete temp
    os.remove(fname)


    return jsonify({
        "result": result,
        "confidence": conf
    })


if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000)
