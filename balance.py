import numpy as np

X = np.load("X.npy")
Y = np.load("Y.npy")

human = np.where(Y == 0)[0]
ai = np.where(Y == 1)[0]

n = min(len(human), len(ai))

np.random.shuffle(human)
np.random.shuffle(ai)

idx = np.concatenate([
    human[:n],
    ai[:n]
])

np.random.shuffle(idx)

Xb = X[idx]
Yb = Y[idx]

np.save("Xb.npy", Xb)
np.save("Yb.npy", Yb)

print("Balanced:", Xb.shape, Yb.shape)
