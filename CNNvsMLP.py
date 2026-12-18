import cv2
import pickle
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
import tkinter as tk
from tkinter import Label, Canvas
from PIL import Image, ImageTk

# ---------- Load Models and Encoder ----------
try:
    mlp_model = load_model("asl_mlp_model.h5")       # MLP-only
    cnn_model = load_model("asl_cnn_model.h5")       # CNN-only
    hybrid_model = load_model("asl_cnn_mlp_classifier.h5")  # Hybrid CNN+MLP
    with open("letter_label_encoder.pkl", "rb") as f:
        letter_encoder = pickle.load(f)
    print("✅ All models and encoder loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    exit()

num_classes = len(letter_encoder.classes_)

# ---------- Mediapipe Setup ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# ---------- GUI ----------
class ASLApp:
    def __init__(self, window):
        self.window = window
        self.window.title("ASL Letter Predictor: MLP vs CNN vs Hybrid")

        # Prediction Label
        self.label_pred = Label(window, text="Predictions:", font=("Arial", 18))
        self.label_pred.pack()

        # Confidence Canvas
        self.canvas_conf = Canvas(window, width=400, height=150)
        self.canvas_conf.pack()

        # Video Frame
        self.canvas_video = Label(window)
        self.canvas_video.pack()

        # Video Capture
        self.cap = cv2.VideoCapture(0)
        self.update_frame()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            pred_texts = {"MLP": "-", "CNN": "-", "Hybrid": "-"}
            confidences = {"MLP": 0, "CNN": 0, "Hybrid": 0}

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]

                # Draw landmarks + connections
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
                )

                # Prepare input for models
                landmark_list = []
                for lm in hand_landmarks.landmark:
                    landmark_list.extend([lm.x, lm.y, lm.z])
                landmark_array = np.array(landmark_list).reshape(1, -1)

                # MLP Prediction
                mlp_pred = mlp_model.predict(landmark_array, verbose=0)
                mlp_class = np.argmax(mlp_pred)
                pred_texts["MLP"] = letter_encoder.classes_[mlp_class]
                confidences["MLP"] = mlp_pred[0][mlp_class]

                # CNN Prediction (reshape to 3D for Conv1D)
                cnn_input = np.expand_dims(landmark_array, axis=2)
                cnn_pred = cnn_model.predict(cnn_input, verbose=0)
                cnn_class = np.argmax(cnn_pred)
                pred_texts["CNN"] = letter_encoder.classes_[cnn_class]
                confidences["CNN"] = cnn_pred[0][cnn_class]

                # Hybrid Prediction
                hybrid_input = np.expand_dims(landmark_array, axis=2)
                hybrid_pred = hybrid_model.predict(hybrid_input, verbose=0)
                hybrid_class = np.argmax(hybrid_pred)
                pred_texts["Hybrid"] = letter_encoder.classes_[hybrid_class]
                confidences["Hybrid"] = hybrid_pred[0][hybrid_class]

            # Update Prediction Label
            pred_display = " | ".join([f"{k}: {v}" for k,v in pred_texts.items()])
            self.label_pred.config(text=pred_display)

            # Draw Confidence Bars
            self.canvas_conf.delete("all")
            bar_width = 100
            spacing = 30
            for idx, key in enumerate(["MLP","CNN","Hybrid"]):
                x0 = 10
                y0 = idx*40 + 10
                x1 = x0 + int(confidences[key]*bar_width)
                y1 = y0 + 20
                self.canvas_conf.create_rectangle(x0, y0, x1, y1, fill="green")
                self.canvas_conf.create_text(x1+40, y0+10, text=f"{key}: {confidences[key]*100:.1f}%", anchor="w")

            # Update Video Frame
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas_video.imgtk = imgtk
            self.canvas_video.configure(image=imgtk)

        self.window.after(10, self.update_frame)

    def __del__(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()

# ---------- Run App ----------
root = tk.Tk()
app = ASLApp(root)
root.mainloop()
