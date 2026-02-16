import streamlit as st
import torch
import torch.nn as nn
import time
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.title("Activation Function Comparison")
st.write("ReLU vs LeakyReLU vs ELU")

# Load dataset
digits = load_digits()
X = digits.data
y = digits.target

# Normalize data
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# Neural network model
class SimpleNN(nn.Module):
    def __init__(self, activation):
        super().__init__()
        self.fc1 = nn.Linear(64, 32)
        self.act = activation
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

# Training function
def train_model(activation_fn):
    model = SimpleNN(activation_fn)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    start = time.time()
    for _ in range(20):
        optimizer.zero_grad()
        output = model(X_train)
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()
    end = time.time()

    with torch.no_grad():
        preds = model(X_test).argmax(dim=1)
        accuracy = (preds == y_test).float().mean().item()

    return accuracy, end - start

# Run comparison
results = {
    "ReLU": train_model(nn.ReLU()),
    "LeakyReLU": train_model(nn.LeakyReLU()),
    "ELU": train_model(nn.ELU())
}

# Display results
st.subheader("Performance Comparison")
for name, (acc, time_taken) in results.items():
    st.write(f"**{name}** → Accuracy: `{acc:.4f}`, Training Time: `{time_taken:.2f} seconds`")
