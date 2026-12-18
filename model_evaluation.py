import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split

# --- 1. Configuration and Loading ---
MODEL_NAME = "asl_cnn_mlp_classifier.h5"  # Or your advanced model name
TEST_SIZE = 0.2
RANDOM_SEED = 42
INPUT_FILE = "asl_landmarks.pkl"

print("🔄 Loading model and data...")
try:
    model = load_model(MODEL_NAME)
    with open('letter_label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    with open(INPUT_FILE, 'rb') as f:
        data_dict = pickle.load(f)
except Exception as e:
    print(f"❌ Error loading files: {e}")
    print("Ensure 'asl_cnn_mlp_classifier.h5', 'letter_label_encoder.pkl', and 'asl_landmarks.pkl' exist.")
    exit()

# --- 2. Prepare Data ---
X = np.array(data_dict['data'])
y = np.array(data_dict['labels'])
y_encoded = label_encoder.transform(y)

# Reshape for CNN input
X = np.expand_dims(X, axis=2)

# Split data
_, X_test, _, y_test = train_test_split(
    X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_encoded
)

# --- 3. Predict Probabilities and Classes ---
print("🔄 Predicting on test data...")
y_pred_proba = model.predict(X_test)
y_pred_classes = np.argmax(y_pred_proba, axis=1)
y_true_classes = y_test  # ✅ Correct: these are already integers

# One-hot encode y_test for ROC curve
lb = LabelBinarizer()
lb.fit(y_true_classes)

y_test_bin = lb.transform(y_true_classes)

# --- 4. ROC Curve ---
roc_auc_macro = roc_auc_score(y_test_bin, y_pred_proba, average="macro")

def plot_roc_curve(y_test_bin, y_pred_proba, label_encoder):
    n_classes = len(label_encoder.classes_)
    plt.figure(figsize=(10, 8))

    # Micro-average ROC
    fpr_micro, tpr_micro, _ = roc_curve(y_test_bin.ravel(), y_pred_proba.ravel())
    roc_auc_micro = auc(fpr_micro, tpr_micro)
    plt.plot(fpr_micro, tpr_micro,
             label=f'Micro-average ROC (AUC = {roc_auc_micro:.2f})',
             color='deeppink', linestyle=':', linewidth=4)

    # Individual class ROC
    colors = plt.cm.get_cmap('Spectral', n_classes)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors(i), lw=1,
                 label=f'{label_encoder.classes_[i]} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Multi-class ROC Curve (Macro AUC: {roc_auc_macro:.2f})')
    plt.legend(loc="lower right", fontsize='small', ncol=2)
    plt.grid(True)
    plt.show()

# --- 5. Confusion Matrix ---
def plot_confusion_matrix(y_true_classes, y_pred_classes, label_encoder):
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(16, 14))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Normalized Confusion Matrix for ASL Classification')
    plt.show()

# --- 6. Run Evaluations ---
plot_roc_curve(y_test_bin, y_pred_proba, label_encoder)
plot_confusion_matrix(y_true_classes, y_pred_classes, label_encoder)

accuracy = np.mean(y_true_classes == y_pred_classes) * 100
print(f"\n✅ Model Accuracy on Test Set: {accuracy:.2f}%")
print(f"✅ ROC AUC (Macro): {roc_auc_macro:.4f}")
