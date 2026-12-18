import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam

# --- 1. Data Loading and Preparation (MISSING SECTION) ---

INPUT_FILE = "asl_landmarks.pkl"
MODEL_NAME = "asl_cnn_mlp_classifier.h5"
TEST_SIZE = 0.2
RANDOM_SEED = 42

print("Loading data from:", INPUT_FILE)
try:
    with open(INPUT_FILE, 'rb') as f:
        data_dict = pickle.load(f)
except FileNotFoundError:
    print(f"Error: {INPUT_FILE} not found. Ensure the preprocessing script ran successfully.")
    exit()

X = np.array(data_dict['data'])
y = np.array(data_dict['labels'])

# Label Encoding
label_encoder = LabelBinarizer()
y_encoded = label_encoder.fit_transform(y)
num_classes = y_encoded.shape[1]

# Data Split (Defines X_train and X_test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_encoded
)
print(f"Training samples: {len(X_train)}")

# --- 2. Advanced Model Preparation (Your original code starts here) ---

# Reshape the input data from (N_samples, 63) to (N_samples, 63, 1) for Conv1D
X_train_cnn = np.expand_dims(X_train, axis=2)
X_test_cnn = np.expand_dims(X_test, axis=2) 
input_shape = X_train_cnn.shape[1:]  # (63, 1)

def build_advanced_cnn_mlp_model(input_shape, num_classes):
    model = Sequential()
    
    # CNN Part
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.2))
    
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.2))
    
    model.add(Flatten())
    
    # MLP Part
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))
    
    # Output layer
    model.add(Dense(num_classes, activation='softmax'))
    
    return model

# Initialize and compile the model
advanced_model = build_advanced_cnn_mlp_model(input_shape, num_classes)
advanced_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
advanced_model.summary()

# --- 3. Training ---
print("\nStarting Model Training...")
history = advanced_model.fit(
    X_train_cnn, y_train,
    validation_data=(X_test_cnn, y_test),
    epochs=50, 
    batch_size=32,
    verbose=1
)


advanced_model.save(MODEL_NAME)
print(f"\n✅ Training complete. Model saved as: {MODEL_NAME}")