import cv2
import numpy as np
import pickle
import tkinter as tk
from tkinter import filedialog, Label, Frame, Canvas, Button
from PIL import Image, ImageTk
import mediapipe as mp
from tensorflow.keras.models import load_model

# ---------- Load Models and Encoder ----------
try:
    mlp_model = load_model("asl_mlp_model.h5")
    cnn_model = load_model("asl_cnn_model.h5")
    hybrid_model = load_model("asl_cnn_mlp_classifier.h5")
    with open("letter_label_encoder.pkl", "rb") as f:
        letter_encoder = pickle.load(f)
    print("✅ Models and encoder loaded!")
except Exception as e:
    print("❌ Error loading models:", e)
    exit()

num_classes = len(letter_encoder.classes_)

# ---------- Mediapipe Setup ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

# ---------- GUI ----------
class ASLUploadApp:
    def __init__(self, window):
        self.window = window
        self.window.title("ASL Letter Predictor")
        self.window.geometry("600x700")
        self.window.config(bg="#f0f0f0")

        # ----- Title -----
        title = Label(window, text="American Sign Language Predictor", font=("Helvetica", 20, "bold"), bg="#f0f0f0")
        title.pack(pady=10)

        # ----- Image Frame -----
        self.frame_image = Frame(window, bg="#ffffff", bd=2, relief="groove")
        self.frame_image.pack(padx=10, pady=10, fill="both", expand=True)
        self.canvas_image = Label(self.frame_image)
        self.canvas_image.pack()

        # ----- Predictions Frame -----
        self.frame_pred = Frame(window, bg="#ffffff", bd=2, relief="groove")
        self.frame_pred.pack(padx=10, pady=5, fill="x")
        self.label_pred = Label(self.frame_pred, text="Predictions:", font=("Helvetica", 16), bg="#ffffff")
        self.label_pred.pack(pady=5)

        # ----- Confidence Bars Frame -----
        self.frame_conf = Frame(window, bg="#ffffff", bd=2, relief="groove")
        self.frame_conf.pack(padx=10, pady=5, fill="x")
        self.canvas_conf = Canvas(self.frame_conf, width=500, height=150, bg="#ffffff", highlightthickness=0)
        self.canvas_conf.pack()

        # ----- Upload Button -----
        self.btn_upload = Button(window, text="Upload Image", font=("Helvetica", 14), bg="#4CAF50", fg="white", command=self.upload_image)
        self.btn_upload.pack(pady=10)

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
        )
        if not file_path:
            return

        img = cv2.imread(file_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Preprocess image
        img = cv2.resize(img, (320, 320))
        img = cv2.convertScaleAbs(img, alpha=1.2, beta=30)

        # Hand detection
        results = hands.process(img)
        if not results.multi_hand_landmarks:
            results = hands.process(cv2.flip(img, 1))  # try flipped

        pred_texts = {"MLP":"-", "CNN":"-", "Hybrid":"-"}
        confidences = {"MLP":0, "CNN":0, "Hybrid":0}

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmarks
            landmark_list = []
            for lm in hand_landmarks.landmark:
                landmark_list.extend([lm.x, lm.y, lm.z])
            landmark_array = np.array(landmark_list).reshape(1, -1)

            # MLP Prediction
            mlp_pred = mlp_model.predict(landmark_array, verbose=0)
            mlp_class = np.argmax(mlp_pred)
            pred_texts["MLP"] = letter_encoder.classes_[mlp_class]
            confidences["MLP"] = mlp_pred[0][mlp_class]

            # CNN Prediction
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

        # Update Predictions Label
        pred_display = " | ".join([f"{k}: {v}" for k, v in pred_texts.items()])
        self.label_pred.config(text=pred_display)

        # Draw Confidence Bars
        self.canvas_conf.delete("all")
        bar_width = 150
        spacing = 40
        for idx, key in enumerate(["MLP","CNN","Hybrid"]):
            x0 = 10
            y0 = idx*50 + 20
            x1 = x0 + int(confidences[key]*bar_width)
            y1 = y0 + 25
            self.canvas_conf.create_rectangle(x0, y0, x1, y1, fill="#4CAF50")
            self.canvas_conf.create_text(x1+60, y0+12, text=f"{key}: {confidences[key]*100:.1f}%", anchor="w", font=("Helvetica", 12))

        # Show Image
        img_pil = Image.fromarray(img)
        imgtk = ImageTk.PhotoImage(image=img_pil)
        self.canvas_image.imgtk = imgtk
        self.canvas_image.configure(image=imgtk)

# ---------- Run App ----------
root = tk.Tk()
app = ASLUploadApp(root)
root.mainloop()
