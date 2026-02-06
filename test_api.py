import base64
import requests

API_KEY = "123456"

with open("test.mp3", "rb") as f:
    audio = f.read()

b64 = base64.b64encode(audio).decode()

url = "http://127.0.0.1:5000/detect"

headers = {
    "x-api-key": API_KEY
}

data = {
    "audio_base64": b64
}

res = requests.post(
    url,
    json=data,
    headers=headers
)

print(res.json())
