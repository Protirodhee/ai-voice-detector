import torch
import torch.nn as nn
import numpy as np


# Load balanced data
X = np.load("Xb.npy")
Y = np.load("Yb.npy")

# Convert to torch tensors
X = torch.tensor(X).float()
Y = torch.tensor(Y).long()


# Neural Network Model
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


# Create model
model = Model()

# Loss + Optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# Training Loop
epochs = 25

for epoch in range(epochs):

    output = model(X)

    loss = loss_fn(output, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/{epochs}  Loss: {loss.item():.4f}")


# Save trained model
torch.save(model.state_dict(), "model.pth")

print("\n✅ Training complete!")
print("✅ Model saved as model.pth")
