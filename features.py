import librosa
import numpy as np

def extract(path):

    y, sr = librosa.load(path, sr=16000)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=40
    )

    return np.mean(mfcc.T, axis=0)
