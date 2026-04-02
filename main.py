"""
TEAM AKH — Heart Disease Diagnosis
Main Training Script

Usage:
    python main.py                          # auto-downloads UCI dataset
    python main.py --data data/heart.csv   # use local CSV
    python main.py --epochs 2000 --lr 0.005
"""

import os
import sys
import argparse
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neural_network import NeuralNetwork
from utils.data_preprocessing import load_data, preprocess, FEATURE_NAMES
from utils.evaluation import (
    compute_metrics, print_metrics,
    plot_training_history, plot_confusion_matrix,
    plot_network_architecture, plot_roc_curve
)


def parse_args():
    parser = argparse.ArgumentParser(description='TEAM AKH — Heart Disease NN')
    parser.add_argument('--data',    type=str,   default=None,  help='Path to CSV dataset')
    parser.add_argument('--epochs',  type=int,   default=1000,  help='Training epochs')
    parser.add_argument('--lr',      type=float, default=0.01,  help='Learning rate')
    parser.add_argument('--batch',   type=int,   default=32,    help='Batch size')
    parser.add_argument('--no-plot', action='store_true',       help='Disable plots')
    return parser.parse_args()


def predict_patient(model, scaler_params, patient_data):
    """
    Predict risk for a single patient.
    patient_data: dict with feature names as keys
    """
    x = np.array([patient_data.get(f, 0) for f in FEATURE_NAMES], dtype=float)
    x_norm = (x - scaler_params['min']) / scaler_params['range']
    x_norm = x_norm.reshape(1, -1)
    prob = model.predict_proba(x_norm)[0]
    risk = " HIGH RISK" if prob >= 0.5 else " LOW RISK"
    return prob, risk


def main():
    args = parse_args()

    print("\n" + "="*60)
    print("      TEAM AKH — Heart Disease Neural Network  ")
    print("="*60)

    # ─── 1. Load & Preprocess ───────────────────────────────
    print("\n Loading dataset...")
    df = load_data(args.data)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = preprocess(df)

    # ─── 2. Build Model ─────────────────────────────────────
    print("\n Building Neural Network...")
    layer_sizes = [13, 16, 8, 1]
    model = NeuralNetwork(layer_sizes=layer_sizes, learning_rate=args.lr)

    print(f"   Architecture : {' → '.join(str(s) for s in layer_sizes)}")
    print(f"   Learning Rate: {args.lr}")
    print(f"   Batch Size   : {args.batch}")
    print(f"   Epochs       : {args.epochs}")

    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))
    print(f"   Total Params : {total_params}")

    # ─── 3. Visualize Architecture ──────────────────────────
    if not args.no_plot:
        print("\n Plotting architecture...")
        os.makedirs('results', exist_ok=True)
        plot_network_architecture(layer_sizes, save_path='results/architecture.png')

    # ─── 4. Train ───────────────────────────────────────────
    print(f"\n Training for {args.epochs} epochs...")
    model.train(X_train, y_train, X_val, y_val,
                epochs=args.epochs, batch_size=args.batch, verbose=True)

    # ─── 5. Evaluate ────────────────────────────────────────
    print("\n Evaluating on Test Set...")
    y_proba = model.predict_proba(X_test)
    metrics = compute_metrics(y_test, y_proba)
    print_metrics(metrics, "Test")

    # Also show val metrics
    v_proba = model.predict_proba(X_val)
    v_metrics = compute_metrics(y_val, v_proba)
    print_metrics(v_metrics, "Validation")

    # ─── 6. Plots ───────────────────────────────────────────
    if not args.no_plot:
        print("\n Generating plots...")
        plot_training_history(
            model.train_losses, model.val_losses,
            model.train_accuracies, model.val_accuracies,
            save_path='results/training_history.png'
        )
        plot_confusion_matrix(
            metrics['confusion_matrix'],
            save_path='results/confusion_matrix.png'
        )
        auc = plot_roc_curve(y_test, y_proba, save_path='results/roc_curve.png')
        print(f"\n   AUC Score: {auc:.4f}")

    # ─── 7. Demo Prediction ─────────────────────────────────
    print("\n" + "="*60)
    print("    Demo: Predicting for Sample Patients")
    print("="*60)

    sample_patients = [
        {
            # Typical High-Risk: older male, chest pain, high BP
            'name':     'Patient A (Likely High Risk)',
            'age': 63,  'sex': 1,    'cp': 3,    'trestbps': 145,
            'chol': 233,'fbs': 1,    'restecg': 0,'thalach': 150,
            'exang': 0, 'oldpeak': 2.3,'slope': 0, 'ca': 0, 'thal': 6
        },
        {
            # Typical Low-Risk: younger female, asymptomatic
            'name':     'Patient B (Likely Low Risk)',
            'age': 45,  'sex': 0,    'cp': 0,    'trestbps': 120,
            'chol': 198,'fbs': 0,    'restecg': 0,'thalach': 170,
            'exang': 0, 'oldpeak': 0.0,'slope': 2, 'ca': 0, 'thal': 3
        },
    ]

    for p in sample_patients:
        name = p.pop('name')
        prob, risk = predict_patient(model, scaler, p)
        print(f"\n  {name}")
        print(f"  Probability (High Risk): {prob:.4f} ({prob*100:.1f}%)")
        print(f"  Classification         : {risk}")

    print("\n Project Complete! Results saved in /results/")
    print("="*60 + "\n")

    return model, metrics


if __name__ == '__main__':
    main()
