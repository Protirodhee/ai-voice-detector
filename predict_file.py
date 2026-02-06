import sys
import torch
import torch.nn as nn
import numpy as np
import librosa


# SAME MODEL AS train.py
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


# Load model
model = Model()
model.load_state_dict(torch.load("model.pth"))
model.eval()


# Extract MFCC
def extract(path):
    y, sr = librosa.load(path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)


# Get file name
file = sys.argv[1]

feat = extract(file)
x = torch.tensor(feat).float()

# Prediction
out = model(x)
prob = torch.softmax(out, dim=0)

pred = torch.argmax(prob).item()
conf = float(prob.max())

# Result
if pred == 0:
    print("✅ HUMAN VOICE")
else:
    print("🤖 AI VOICE")

print("Confidence:", round(conf, 3))
