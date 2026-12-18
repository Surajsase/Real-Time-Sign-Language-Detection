# preprocess_dataset_safe.py
import os
import cv2
import numpy as np
import pickle
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ---------- CONFIG ----------
DATASET_DIR = r"D:\My_Datasets\word_phrase_data"  # Folder containing subfolders for each word
IMG_HEIGHT, IMG_WIDTH = 128, 128  # smaller size to reduce memory usage
OUTPUT_FILE = "processed_data.pkl"

# ---------- LOAD IMAGES ----------
images = []
labels = []

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(f"Data directory not found: {DATASET_DIR}")

print(f"Found classes: {os.listdir(DATASET_DIR)}")

for label in os.listdir(DATASET_DIR):
    folder_path = os.path.join(DATASET_DIR, label)
    if not os.path.isdir(folder_path):
        continue

    img_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"\nProcessing class '{label}' ({len(img_files)} images)")
    
    for img_file in tqdm(img_files, desc=f"{label}"):
        img_path = os.path.join(folder_path, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue  # skip broken images
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(np.array(img, dtype=np.float32) / 255.0)
        labels.append(label)

# ---------- CONVERT TO NUMPY ARRAYS ----------
images = np.array(images, dtype=np.float32)
labels = np.array(labels)

print(f"\nTotal images loaded: {len(images)}")
print(f"Classes: {np.unique(labels)}")

# ---------- ENCODE LABELS ----------
le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
labels_encoded = to_categorical(labels_encoded)
print("Labels encoded. Example:", labels_encoded[0])

# ---------- SPLIT DATA ----------
X_train, X_val, y_train, y_val = train_test_split(
    images, labels_encoded, test_size=0.2, random_state=42, stratify=labels
)
print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")

# ---------- SAVE PROCESSED DATA ----------
data = {
    "X_train": X_train,
    "X_val": X_val,
    "y_train": y_train,
    "y_val": y_val,
    "label_encoder": le.classes_
}

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(data, f)

print(f"✅ Preprocessed data saved as {OUTPUT_FILE}")
