import os
import numpy as np
from features import extract

X = []
Y = []

AUDIO_EXT = (".mp3", ".wav", ".flac", ".ogg")

def load(folder, label):

    count = 0

    for root, _, files in os.walk(folder):

        for f in files:

            if not f.lower().endswith(AUDIO_EXT):
                continue

            path = os.path.join(root,f)

            try:
                feat = extract(path)

                X.append(feat)
                Y.append(label)

                count += 1

            except Exception as e:
                pass

    print("Loaded", count, "from", folder)


load("dataset/human",0)   # Human
load("dataset/ai",1)      # AI

X = np.array(X)
Y = np.array(Y)

np.save("X.npy",X)
np.save("Y.npy",Y)

print("Final:",X.shape,Y.shape)
