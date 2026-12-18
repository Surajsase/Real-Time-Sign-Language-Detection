# train_full_model_fixed.py

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers

# ---------- LOAD DATA ----------
with open("processed_data.pkl", "rb") as f:
    data = pickle.load(f)

X_train = data["X_train"]
X_val = data["X_val"]
y_train = data["y_train"]
y_val = data["y_val"]
classes = data["label_encoder"]

print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
print(f"Number of classes: {len(classes)}")

# ---------- DATA AUGMENTATION ----------
datagen = ImageDataGenerator(
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.25,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
    fill_mode='nearest',
    preprocessing_function=preprocess_input
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

# ---------- BUILD MODEL ----------
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=X_train.shape[1:])
base_model.trainable = False  # Freeze base layers initially

inputs = Input(shape=X_train.shape[1:])
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x)
x = Dropout(0.5)(x)
outputs = Dense(len(classes), activation='softmax')(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ---------- CALLBACKS ----------
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

# ---------- INITIAL TRAINING ----------
print("\n🔹 Stage 1: Training top layers...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=16, shuffle=True),
    validation_data=val_datagen.flow(X_val, y_val),
    epochs=20,
    callbacks=[early_stop, reduce_lr]
)

# ---------- FINE-TUNING ----------
print("\n🔹 Stage 2: Fine-tuning MobileNetV2...")

# Unfreeze last 25 layers for gradual fine-tuning
base_model.trainable = True
for layer in base_model.layers[:-25]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=5e-6),  # smaller learning rate for fine-tuning
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_finetune = model.fit(
    datagen.flow(X_train, y_train, batch_size=16, shuffle=True),
    validation_data=val_datagen.flow(X_val, y_val),
    epochs=30,
    callbacks=[early_stop, reduce_lr]
)

# ---------- SAVE MODEL ----------
model.save("sign_language_full_model.keras")
print("\n✅ Best model trained and saved as sign_language_full_model.keras")

# ---------- EVALUATION ----------
val_loss, val_acc = model.evaluate(val_datagen.flow(X_val, y_val))
print(f"\n📊 Final Validation Accuracy: {val_acc * 100:.2f}%")
