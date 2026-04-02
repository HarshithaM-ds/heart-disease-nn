"""
TEAM AKH - Model Evaluation & Visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch


# ─────────────────────────────────────────────────────
# 1. METRICS
# ─────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred_proba, threshold=0.5):
    y_pred = (y_pred_proba >= threshold).astype(int)

    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))

    accuracy    = (TP + TN) / len(y_true)
    precision   = TP / (TP + FP + 1e-10)
    recall      = TP / (TP + FN + 1e-10)       # Sensitivity
    specificity = TN / (TN + FP + 1e-10)
    f1          = 2 * precision * recall / (precision + recall + 1e-10)

    return {
        'accuracy':    accuracy,
        'precision':   precision,
        'recall':      recall,
        'specificity': specificity,
        'f1_score':    f1,
        'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN,
        'confusion_matrix': np.array([[TN, FP], [FN, TP]])
    }


def print_metrics(metrics, dataset_name="Test"):
    print(f"\n{'='*50}")
    print(f"  📋 {dataset_name} Set Evaluation Results  ")
    print(f"{'='*50}")
    print(f"  Accuracy    : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision   : {metrics['precision']:.4f}")
    print(f"  Recall      : {metrics['recall']:.4f}  (Sensitivity)")
    print(f"  Specificity : {metrics['specificity']:.4f}")
    print(f"  F1 Score    : {metrics['f1_score']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"             Pred Low  Pred High")
    print(f"  True Low    {metrics['TN']:5d}     {metrics['FP']:5d}")
    print(f"  True High   {metrics['FN']:5d}     {metrics['TP']:5d}")
    print(f"{'='*50}")


# ─────────────────────────────────────────────────────
# 2. PLOTTING
# ─────────────────────────────────────────────────────

COLORS = {
    'primary':   '#E63946',
    'secondary': '#457B9D',
    'accent':    '#F4A261',
    'light':     '#A8DADC',
    'bg':        '#1D3557',
    'text':      '#F1FAEE',
}


def plot_training_history(train_losses, val_losses, train_accs, val_accs, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0F1923')

    for ax in axes:
        ax.set_facecolor('#0F1923')
        ax.tick_params(colors='#A8DADC')
        for spine in ax.spines.values():
            spine.set_edgecolor('#457B9D')

    epochs = range(1, len(train_losses) + 1)

    # Loss
    axes[0].plot(epochs, train_losses, color=COLORS['primary'],   lw=2, label='Train Loss')
    axes[0].plot(epochs, val_losses,   color=COLORS['secondary'], lw=2, label='Val Loss', linestyle='--')
    axes[0].set_title('Loss Curve', color=COLORS['text'], fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch', color=COLORS['light'])
    axes[0].set_ylabel('Binary Cross-Entropy Loss', color=COLORS['light'])
    axes[0].legend(facecolor='#1D3557', labelcolor=COLORS['text'])
    axes[0].grid(alpha=0.15, color='#457B9D')

    # Accuracy
    axes[1].plot(epochs, [a*100 for a in train_accs], color=COLORS['accent'],   lw=2, label='Train Acc')
    axes[1].plot(epochs, [a*100 for a in val_accs],   color=COLORS['light'], lw=2, label='Val Acc', linestyle='--')
    axes[1].set_title('Accuracy Curve', color=COLORS['text'], fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch', color=COLORS['light'])
    axes[1].set_ylabel('Accuracy (%)', color=COLORS['light'])
    axes[1].legend(facecolor='#1D3557', labelcolor=COLORS['text'])
    axes[1].grid(alpha=0.15, color='#457B9D')

    plt.suptitle('TEAM AKH — Training History', color=COLORS['text'],
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150, facecolor='#0F1923')
        print(f"   💾 Saved → {save_path}")
    plt.show()


def plot_confusion_matrix(cm, save_path=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0F1923')
    ax.set_facecolor('#0F1923')

    labels = [['TN', 'FP'], ['FN', 'TP']]
    cmap   = plt.cm.Blues

    im = ax.imshow(cm, cmap=cmap, vmin=0)
    plt.colorbar(im, ax=ax)

    categories = ['Low Risk', 'High Risk']
    ax.set_xticks([0, 1]); ax.set_xticklabels(categories, color=COLORS['text'])
    ax.set_yticks([0, 1]); ax.set_yticklabels(categories, color=COLORS['text'])
    ax.set_xlabel('Predicted', color=COLORS['light'], fontsize=11)
    ax.set_ylabel('Actual',    color=COLORS['light'], fontsize=11)
    ax.set_title('Confusion Matrix', color=COLORS['text'], fontsize=13, fontweight='bold')

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i,j]}",
                    ha='center', va='center', fontsize=14,
                    color='white' if cm[i,j] > cm.max()/2 else 'black',
                    fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150, facecolor='#0F1923')
        print(f"   💾 Saved → {save_path}")
    plt.show()


def plot_network_architecture(layer_sizes, save_path=None):
    """Draws the neural network architecture."""
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor('#0F1923')
    ax.set_facecolor('#0F1923')
    ax.set_xlim(-0.5, len(layer_sizes) - 0.5)
    ax.set_ylim(-0.5, 1.5)
    ax.axis('off')

    layer_labels = ['Input\nLayer', 'Hidden\nLayer 1', 'Hidden\nLayer 2', 'Output\nLayer']
    node_colors  = [COLORS['secondary'], COLORS['accent'], COLORS['accent'], COLORS['primary']]
    max_nodes    = max(layer_sizes)

    node_positions = []
    for l_idx, n_nodes in enumerate(layer_sizes):
        display = min(n_nodes, 8)
        positions = []
        for n_idx in range(display):
            y = 0.5 + (n_idx - display/2 + 0.5) * (0.9 / max(display, 1))
            positions.append((l_idx, y))
        node_positions.append(positions)

        # Draw truncation indicator
        if n_nodes > 8:
            ax.text(l_idx, 0.5 - (display/2) * (0.9/display) - 0.07,
                    f'...({n_nodes})', ha='center', va='top',
                    color=COLORS['light'], fontsize=8)

        ax.text(l_idx, 1.35, layer_labels[l_idx],
                ha='center', va='center', color=COLORS['text'],
                fontsize=10, fontweight='bold')
        ax.text(l_idx, 1.15, f'({n_nodes} neurons)',
                ha='center', va='center', color=COLORS['light'], fontsize=8)

    # Connections
    for l in range(len(node_positions) - 1):
        for (x1, y1) in node_positions[l]:
            for (x2, y2) in node_positions[l + 1]:
                ax.plot([x1, x2], [y1, y2], '-', color='#2E4057', lw=0.5, alpha=0.5, zorder=1)

    # Nodes
    for l_idx, positions in enumerate(node_positions):
        for (x, y) in positions:
            circle = plt.Circle((x, y), 0.045, color=node_colors[l_idx],
                                 zorder=2, ec='white', lw=0.8)
            ax.add_patch(circle)

    # Activation labels
    acts = ['—', 'ReLU', 'ReLU', 'Sigmoid']
    for i, act in enumerate(acts):
        if i > 0:
            ax.text((i-1 + i)/2, -0.3, act, ha='center', va='center',
                    color=COLORS['accent'], fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='#1D3557', edgecolor=COLORS['accent']))

    ax.set_title('TEAM AKH — Neural Network Architecture',
                 color=COLORS['text'], fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150, facecolor='#0F1923')
        print(f"   💾 Saved → {save_path}")
    plt.show()


def plot_roc_curve(y_true, y_proba, save_path=None):
    thresholds = np.linspace(0, 1, 200)
    tprs, fprs = [], []

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        TP = np.sum((y_pred == 1) & (y_true == 1))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        TN = np.sum((y_pred == 0) & (y_true == 0))
        FN = np.sum((y_pred == 0) & (y_true == 1))
        tprs.append(TP / (TP + FN + 1e-10))
        fprs.append(FP / (FP + TN + 1e-10))

    # AUC via trapezoidal rule
    sorted_idx = np.argsort(fprs)
    fprs_s = np.array(fprs)[sorted_idx]
    tprs_s = np.array(tprs)[sorted_idx]
    auc = np.trapz(tprs_s, fprs_s)

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0F1923')
    ax.set_facecolor('#0F1923')

    ax.plot(fprs, tprs, color=COLORS['primary'], lw=2, label=f'ROC Curve (AUC={auc:.3f})')
    ax.plot([0,1], [0,1], '--', color=COLORS['secondary'], lw=1, label='Random Classifier')
    ax.fill_between(fprs_s, tprs_s, alpha=0.1, color=COLORS['primary'])

    ax.set_xlabel('False Positive Rate', color=COLORS['light'])
    ax.set_ylabel('True Positive Rate',  color=COLORS['light'])
    ax.set_title('ROC Curve', color=COLORS['text'], fontsize=13, fontweight='bold')
    ax.legend(facecolor='#1D3557', labelcolor=COLORS['text'])
    ax.tick_params(colors='#A8DADC')
    for spine in ax.spines.values():
        spine.set_edgecolor('#457B9D')
    ax.grid(alpha=0.15, color='#457B9D')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150, facecolor='#0F1923')
        print(f"   💾 Saved → {save_path}")
    plt.show()
    return auc
