# train_cnn_vs_mlp.py
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam

# ---------- Load data ----------
INPUT_FILE = "asl_landmarks.pkl"
with open(INPUT_FILE, 'rb') as f:
    data_dict = pickle.load(f)

X = np.array(data_dict['data'])
y = np.array(data_dict['labels'])

# ---------- Encode labels ----------
label_encoder = LabelBinarizer()
y_encoded = label_encoder.fit_transform(y)
num_classes = y_encoded.shape[1]

# ---------- Train/test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ---------- Prepare CNN input ----------
X_train_cnn = np.expand_dims(X_train, axis=2)
X_test_cnn = np.expand_dims(X_test, axis=2)
input_shape_cnn = X_train_cnn.shape[1:]

# ---------- CNN Model ----------
cnn_model = Sequential([
    Conv1D(32, 3, activation='relu', input_shape=input_shape_cnn),
    MaxPooling1D(2),
    Dropout(0.2),
    Conv1D(64, 3, activation='relu'),
    MaxPooling1D(2),
    Dropout(0.2),
    Flatten(),
    Dense(num_classes, activation='softmax')
])
cnn_model.compile(optimizer=Adam(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
cnn_model.fit(X_train_cnn, y_train, validation_data=(X_test_cnn, y_test), epochs=50, batch_size=32)
cnn_model.save("asl_cnn_model.h5")

# ---------- MLP Model ----------
mlp_model = Sequential([
    Dense(128, activation='relu', input_shape=(63,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])
mlp_model.compile(optimizer=Adam(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
mlp_model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=32)
mlp_model.save("asl_mlp_model.h5")

# ---------- Save label encoder ----------
with open("letter_label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("✅ CNN and MLP models trained and saved successfully!")
