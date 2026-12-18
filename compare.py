# preprocess_cnn_dataset.py
import os
import cv2
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ---------------- CONFIG ----------------
DATASET_DIR =  r"D:\My_Datasets\asl_alphabet_data"  # Folder containing word gesture subfolders
OUTPUT_FILE = "processed_data.pkl"
IMG_HEIGHT, IMG_WIDTH = 224, 224

# ---------------- LOAD IMAGES ----------------
images = []
labels = []

for label in os.listdir(DATASET_DIR):
    folder_path = os.path.join(DATASET_DIR, label)
    if not os.path.isdir(folder_path):
        continue
    for img_file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_file)
        if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        # Resize and normalize
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.array(img, dtype=np.float32) / 255.0


        images.append(img)
        labels.append(label)

# Convert to numpy arrays
X = np.array(images, dtype=np.float32)

y = np.array(labels)

print(f"Total images loaded: {len(X)}")
print(f"Classes found: {np.unique(y)}")

# ---------------- ENCODE LABELS ----------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_onehot = to_categorical(y_encoded)

# ---------------- SPLIT DATA ----------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

# ---------------- SAVE PROCESSED DATA ----------------
data = {
    "X_train": X_train,
    "X_val": X_val,
    "y_train": y_train,
    "y_val": y_val,
    "label_encoder": le.classes_
}

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(data, f)

print(f"✅ Preprocessed dataset saved to {OUTPUT_FILE}")
