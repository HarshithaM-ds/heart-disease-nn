#  TEAM AKH — Heart Disease Diagnosis Neural Network

> Multilayer Feed Forward Neural Network built **from scratch** (pure NumPy)  
> **Binary Classification**: Low Risk vs High Risk for Heart Disease  
> Dataset: UCI Cleveland Heart Disease (303 patients, 13 features)

---

##  File Structure

```
heart_disease_nn/
│
├── main.py                          ← Run this to train & evaluate
├── neural_network.py                ← NN class (forward, backward, train, predict)
├── requirements.txt                 ← numpy, pandas, matplotlib
├── TEAM_AKH_Heart_Disease_NN.ipynb  ← Google Colab notebook (all-in-one)
│
├── utils/
│   ├── data_preprocessing.py        ← Load UCI data, split, normalize
│   └── evaluation.py               ← Metrics, confusion matrix, ROC, plots
│
├── data/                            ← Put heart.csv here (optional)
├── models/                          ← (optional) save model weights
└── results/                         ← Auto-generated plots saved here
```

---

##  Neural Network Architecture

```
Input Layer     Hidden Layer 1   Hidden Layer 2   Output Layer
(13 features)  →  (16 neurons)  →  (8 neurons)  →  (1 neuron)
                    [ReLU]           [ReLU]          [Sigmoid]
```

| Component         | Detail                              |
|-------------------|-------------------------------------|
| Input Features    | 13 (age, sex, cp, BP, chol, ...)    |
| Hidden Layer 1    | 16 neurons, ReLU activation         |
| Hidden Layer 2    | 8 neurons, ReLU activation          |
| Output Layer      | 1 neuron, Sigmoid (0–1 probability) |
| Loss Function     | Binary Cross-Entropy                |
| Optimizer         | Mini-batch Gradient Descent         |
| Weight Init       | Xavier Uniform                      |
| Total Parameters  | ~358                                |

---

##  Key Concepts Explained

### Weights & Biases
- **Weights (W)**: Learnable parameters connecting neurons. Initialized with Xavier uniform.
- **Biases (b)**: Allow the network to shift activation thresholds. Initialized to 0.

### Activation Functions
| Function | Formula              | Used In          |
|----------|----------------------|------------------|
| ReLU     | `max(0, z)`          | Hidden layers    |
| Sigmoid  | `1/(1 + e^-z)`       | Output layer     |

### Forward Pass
```
z = X @ W + b
a = activation(z)
Output = sigmoid(last_z) → probability [0, 1]
```

### Backpropagation
```
δ_output = y_pred - y_true
δ_hidden = (δ_next @ W.T) * relu_derivative(z)
dW = activations.T @ δ / m
W  = W - lr * dW
```

---

##  How to Run

### Option 1: Google Colab (Recommended for beginners)
1. Open `TEAM_AKH_Heart_Disease_NN.ipynb` in Google Colab
2. Click **Runtime → Run All**
3. Dataset downloads automatically from UCI

### Option 2: VS Code / Local
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run with default settings
python main.py

# 3. Run with custom parameters
python main.py --epochs 2000 --lr 0.005 --batch 16

# 4. Use your own dataset
python main.py --data data/heart.csv
```

---

## Expected Results

| Metric      | Expected Range |
|-------------|----------------|
| Accuracy    | 80–86%         |
| F1 Score    | 0.80–0.86      |
| AUC         | 0.85–0.91      |

---

##  Dataset Features (UCI Cleveland)

| Feature   | Description                        | Type       |
|-----------|------------------------------------|------------|
| age       | Age in years                       | Continuous |
| sex       | Sex (1=Male, 0=Female)             | Binary     |
| cp        | Chest pain type (0-3)              | Categorical|
| trestbps  | Resting blood pressure (mmHg)      | Continuous |
| chol      | Serum cholesterol (mg/dl)          | Continuous |
| fbs       | Fasting blood sugar > 120 mg/dl    | Binary     |
| restecg   | Resting ECG results (0-2)          | Categorical|
| thalach   | Max heart rate achieved            | Continuous |
| exang     | Exercise induced angina            | Binary     |
| oldpeak   | ST depression (exercise vs rest)   | Continuous |
| slope     | Slope of peak exercise ST segment  | Categorical|
| ca        | Major vessels (0-3) by fluoroscopy | Discrete   |
| thal      | Thalassemia type (3/6/7)           | Categorical|
| **target**| 0=Low Risk, 1=High Risk            | **Label**  |

---

##  Team AKH
