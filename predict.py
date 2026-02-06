import torch
import numpy as np
from features import extract
import torch.nn as nn


class Model(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(40,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,2)
        )

    def forward(self,x):
        return self.net(x)


# Load model
model = Model()
model.load_state_dict(torch.load("model.pth"))
model.eval()


def predict(path):

    feat = extract(path)

    x = torch.tensor(feat).float()

    out = model(x)

    prob = torch.softmax(out,0)

    conf = float(prob.max())

    res = "AI_GENERATED" if prob.argmax()==1 else "HUMAN"

    return res, round(conf,3)


# Test
if __name__ == "__main__":

    file = "test.mp3"   # change if needed

    r, c = predict(file)

    print("Result:", r)
    print("Confidence:", c)
