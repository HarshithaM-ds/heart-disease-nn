"""
TEAM AKH - Heart Disease Diagnosis
Multilayer Feed Forward Neural Network (From Scratch)
"""

import numpy as np

class NeuralNetwork:
    """
    Multilayer Feed Forward Neural Network
    Architecture: Input(13) -> Hidden1(16) -> Hidden2(8) -> Output(1)
    """

    def __init__(self, layer_sizes=[13, 16, 8, 1], learning_rate=0.01, random_state=42):
        np.random.seed(random_state)
        self.layer_sizes = layer_sizes
        self.lr = learning_rate
        self.weights = []
        self.biases = []
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self._initialize_parameters()

    # ─────────────────────────────────────────────
    # 1. WEIGHT INITIALIZATION (Xavier)
    # ─────────────────────────────────────────────
    def _initialize_parameters(self):
        for i in range(len(self.layer_sizes) - 1):
            n_in  = self.layer_sizes[i]
            n_out = self.layer_sizes[i + 1]
            # Xavier initialization
            limit = np.sqrt(6 / (n_in + n_out))
            W = np.random.uniform(-limit, limit, (n_in, n_out))
            b = np.zeros((1, n_out))
            self.weights.append(W)
            self.biases.append(b)

    # ─────────────────────────────────────────────
    # 2. ACTIVATION FUNCTIONS
    # ─────────────────────────────────────────────
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def sigmoid_derivative(self, a):
        return a * (1 - a)

    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, z):
        return (z > 0).astype(float)

    # ─────────────────────────────────────────────
    # 3. FORWARD PASS
    # ─────────────────────────────────────────────
    def forward(self, X):
        self.activations = [X]
        self.z_values    = []

        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = self.activations[-1] @ W + b
            self.z_values.append(z)

            # Hidden layers → ReLU | Output layer → Sigmoid
            if i < len(self.weights) - 1:
                a = self.relu(z)
            else:
                a = self.sigmoid(z)
            self.activations.append(a)

        return self.activations[-1]

    # ─────────────────────────────────────────────
    # 4. LOSS (Binary Cross-Entropy)
    # ─────────────────────────────────────────────
    def compute_loss(self, y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    # ─────────────────────────────────────────────
    # 5. BACKWARD PASS (Backpropagation)
    # ─────────────────────────────────────────────
    def backward(self, X, y):
        m = X.shape[0]
        dW_list = [None] * len(self.weights)
        db_list = [None] * len(self.biases)

        # Output layer gradient
        delta = self.activations[-1] - y   # dL/dz for sigmoid + BCE

        for i in reversed(range(len(self.weights))):
            dW_list[i] = (self.activations[i].T @ delta) / m
            db_list[i] = np.mean(delta, axis=0, keepdims=True)

            if i > 0:
                delta = (delta @ self.weights[i].T) * self.relu_derivative(self.z_values[i - 1])

        # Update weights & biases
        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * dW_list[i]
            self.biases[i]  -= self.lr * db_list[i]

    # ─────────────────────────────────────────────
    # 6. TRAIN
    # ─────────────────────────────────────────────
    def train(self, X_train, y_train, X_val, y_val, epochs=1000, batch_size=32, verbose=True):
        y_train = y_train.reshape(-1, 1)
        y_val   = y_val.reshape(-1, 1)
        m = X_train.shape[0]

        for epoch in range(1, epochs + 1):
            # Mini-batch shuffle
            indices = np.random.permutation(m)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            for start in range(0, m, batch_size):
                Xb = X_shuffled[start:start + batch_size]
                yb = y_shuffled[start:start + batch_size]
                self.forward(Xb)
                self.backward(Xb, yb)

            # Record metrics every epoch
            train_pred = self.forward(X_train)
            val_pred   = self.forward(X_val)

            tl = self.compute_loss(y_train, train_pred)
            vl = self.compute_loss(y_val,   val_pred)
            ta = self.accuracy(y_train, train_pred)
            va = self.accuracy(y_val,   val_pred)

            self.train_losses.append(tl)
            self.val_losses.append(vl)
            self.train_accuracies.append(ta)
            self.val_accuracies.append(va)

            if verbose and epoch % 100 == 0:
                print(f"Epoch {epoch:4d}/{epochs}  "
                      f"Train Loss: {tl:.4f}  Val Loss: {vl:.4f}  "
                      f"Train Acc: {ta:.2%}  Val Acc: {va:.2%}")

    # ─────────────────────────────────────────────
    # 7. PREDICT
    # ─────────────────────────────────────────────
    def predict(self, X, threshold=0.5):
        probs = self.forward(X)
        return (probs >= threshold).astype(int).flatten()

    def predict_proba(self, X):
        return self.forward(X).flatten()

    def accuracy(self, y_true, y_pred):
        preds = (y_pred >= 0.5).astype(int)
        return np.mean(preds == y_true)
