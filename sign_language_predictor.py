import cv2
import pickle
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk

# ---------- Load Models and Encoders ----------
try:
    letter_model = load_model("asl_cnn_mlp_classifier.h5")
    with open("letter_label_encoder.pkl", "rb") as f:
        letter_encoder = pickle.load(f)
    print("✅ Letter model and encoder loaded successfully!")
except Exception as e:
    print(f"❌ Error loading letter model or encoder: {e}")
    letter_model = None
    letter_encoder = None

try:
    word_model = load_model("sign_language_full_model.keras")
    with open("word_label_encoder.pkl", "rb") as f:
        word_encoder = pickle.load(f)
    print("✅ Word model and encoder loaded successfully!")
except Exception as e:
    print(f"⚠️ Word model not found. Running in LETTER mode only. Error: {e}")
    word_model = None
    word_encoder = None

# Exit only if the essential (letter) model is missing
if letter_model is None or letter_encoder is None:
    print("❌ Missing letter model or encoder. Exiting.")
    exit()

# ---------- Mediapipe Hands Setup ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# ---------- GUI Setup ----------
class SignLanguageApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Sign Language Predictor with Accuracy")
        self.mode = "letter"

        self.label_mode = Label(window, text="Mode: Letter", font=("Arial", 16))
        self.label_mode.pack(pady=5)

        self.label_prediction = Label(window, text="Prediction: None", font=("Arial", 24))
        self.label_prediction.pack(pady=10)

        self.label_accuracy = Label(window, text="Accuracy: 0%", font=("Arial", 16), fg="green")
        self.label_accuracy.pack(pady=5)

        self.btn_switch = Button(window, text="Switch Mode", command=self.switch_mode)
        self.btn_switch.pack(pady=5)

        if word_model is None or word_encoder is None:
            self.btn_switch.config(state=tk.DISABLED)
            self.label_mode.config(text="Mode: Letter (Word mode unavailable)")

        self.canvas = Label(window)
        self.canvas.pack(pady=10)

        # If CNN model exists, get its input shape dynamically
        self.word_input_shape = None
        if word_model is not None:
            self.word_input_shape = word_model.input_shape[1:3]
            print(f"🧠 Word model expects input shape: {self.word_input_shape}")

        self.cap = cv2.VideoCapture(0)
        self.update_frame()

    def switch_mode(self):
        if word_model is not None and word_encoder is not None:
            self.mode = "word" if self.mode == "letter" else "letter"
            self.label_mode.config(text=f"Mode: {'Word' if self.mode=='word' else 'Letter'}")

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            pred_text = "..."
            pred_confidence = 0.0

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Extract landmarks for letter mode
                landmark_list = []
                for lm in hand_landmarks.landmark:
                    landmark_list.extend([lm.x, lm.y, lm.z])
                landmark_array = np.array(landmark_list).reshape(1, -1)

                if self.mode == "letter":
                    pred = letter_model.predict(landmark_array)
                    class_idx = np.argmax(pred)
                    pred_confidence = float(np.max(pred))  # Highest confidence score
                    pred_text = letter_encoder.classes_[class_idx]

                elif word_model is not None:
                    img = cv2.resize(frame, self.word_input_shape)
                    img_array = np.expand_dims(img, axis=0) / 255.0
                    pred = word_model.predict(img_array)
                    class_idx = np.argmax(pred)
                    pred_confidence = float(np.max(pred))
                    if hasattr(word_encoder, "inverse_transform"):
                        pred_text = word_encoder.inverse_transform([class_idx])[0]
                    else:
                        pred_text = word_encoder[class_idx]

                else:
                    pred_text = "Letter mode only"

                # Update UI labels
                self.label_prediction.config(text=f"Prediction: {pred_text}")
                self.label_accuracy.config(text=f"Accuracy: {pred_confidence*100:.2f}%")

            # Update GUI frame
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas.imgtk = imgtk
            self.canvas.configure(image=imgtk)

        self.window.after(10, self.update_frame)

    def __del__(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()


# ---------- Run App ----------
root = tk.Tk()
app = SignLanguageApp(root)
root.mainloop()
