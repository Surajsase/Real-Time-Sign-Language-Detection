import cv2
import pickle
import numpy as np
import mediapipe as mp
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
from tkinter import filedialog

# ---------- Load Models ----------
try:
    hybrid_model = load_model("asl_cnn_mlp_classifier.h5")
    cnn_model = load_model("asl_cnn_model.h5")
    mlp_model = load_model("asl_mlp_model.h5")
    with open("letter_label_encoder.pkl", "rb") as f:
        letter_encoder = pickle.load(f)
    print("✅ All models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    exit()

# ---------- Mediapipe Setup ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_video = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# ---------- Main App ----------
class ASLApp(ttk.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("🧠 ASL Multi-Predictor")
        self.geometry("1200x750")

        self.cap = None
        self.current_frame = None

        # --- Sidebar ---
        sidebar = ttk.Frame(self, bootstyle=SECONDARY, width=220)
        sidebar.pack(side=LEFT, fill=Y)
        ttk.Label(sidebar, text="🤖 ASL Predictor", font=("Helvetica", 18, "bold")).pack(pady=25)

        ttk.Button(sidebar, text="📹 Hybrid Predictor", bootstyle=SUCCESS, command=self.show_hybrid).pack(pady=10, fill=X)
        ttk.Button(sidebar, text="🧠 CNN vs MLP", bootstyle=INFO, command=self.show_cnn_mlp).pack(pady=10, fill=X)
        ttk.Button(sidebar, text="🖼️ Image Upload", bootstyle=PRIMARY, command=self.show_upload).pack(pady=10, fill=X)
        ttk.Button(sidebar, text="❌ Exit", bootstyle=DANGER, command=self.destroy).pack(side=BOTTOM, pady=25, fill=X)

        # --- Main Container ---
        self.container = ttk.Frame(self)
        self.container.pack(side=RIGHT, fill=BOTH, expand=True, padx=15, pady=15)

        self.frames = {}
        self.create_hybrid_frame()
        self.create_cnn_mlp_frame()
        self.create_upload_frame()
        self.show_frame("Hybrid")

    # ---------- Frame Switch ----------
    def show_frame(self, name):
        for frame in self.frames.values():
            frame.pack_forget()
        frame = self.frames[name]
        frame.pack(fill=BOTH, expand=True)
        self.current_frame = name

    # ---------- Hybrid Predictor ----------
    def create_hybrid_frame(self):
        frame = ttk.Frame(self.container)
        ttk.Label(frame, text="Hybrid Predictor", font=("Helvetica", 22, "bold")).pack(pady=10)
        self.canvas_hybrid = ttk.Label(frame)
        self.canvas_hybrid.pack(pady=10)
        self.label_hybrid_pred = ttk.Label(frame, text="Prediction: None", font=("Helvetica", 18))
        self.label_hybrid_pred.pack()
        self.frames["Hybrid"] = frame

    def update_hybrid(self):
        if not self.cap or not self.cap.isOpened():
            return
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands_video.process(rgb)
            pred_text = "None"

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(rgb, hand, mp_hands.HAND_CONNECTIONS)
                landmarks = [coord for lm in hand.landmark for coord in (lm.x, lm.y, lm.z)]
                arr = np.expand_dims(np.array(landmarks).reshape(1, -1), axis=2)
                pred = hybrid_model.predict(arr, verbose=0)
                idx = np.argmax(pred)
                conf = pred[0][idx]
                pred_text = f"{letter_encoder.classes_[idx]} ({conf * 100:.1f}%)"

            self.label_hybrid_pred.config(text=f"Prediction: {pred_text}")
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            self.canvas_hybrid.imgtk = imgtk
            self.canvas_hybrid.configure(image=imgtk)

        if self.current_frame == "Hybrid":
            self.after(10, self.update_hybrid)

    # ---------- CNN vs MLP ----------
    def create_cnn_mlp_frame(self):
        frame = ttk.Frame(self.container)
        ttk.Label(frame, text="CNN vs MLP vs Hybrid", font=("Helvetica", 22, "bold")).pack(pady=10)
        self.label_cnn_pred = ttk.Label(frame, text="Predictions:", font=("Helvetica", 16))
        self.label_cnn_pred.pack()
        self.canvas_conf = ttk.Canvas(frame, width=500, height=150)
        self.canvas_conf.pack(pady=5)
        self.canvas_video = ttk.Label(frame)
        self.canvas_video.pack()
        self.frames["Compare"] = frame

    def update_cnn_mlp(self):
        if not self.cap or not self.cap.isOpened():
            return
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands_video.process(rgb)
            texts = {"MLP": "-", "CNN": "-", "Hybrid": "-"}
            confs = {"MLP": 0, "CNN": 0, "Hybrid": 0}

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(rgb, hand, mp_hands.HAND_CONNECTIONS)
                landmarks = [coord for lm in hand.landmark for coord in (lm.x, lm.y, lm.z)]
                arr = np.array(landmarks).reshape(1, -1)

                mlp_p = mlp_model.predict(arr, verbose=0)
                cnn_p = cnn_model.predict(np.expand_dims(arr, axis=2), verbose=0)
                hyb_p = hybrid_model.predict(np.expand_dims(arr, axis=2), verbose=0)
                preds = {"MLP": mlp_p, "CNN": cnn_p, "Hybrid": hyb_p}

                for name, p in preds.items():
                    idx = np.argmax(p)
                    texts[name] = letter_encoder.classes_[idx]
                    confs[name] = p[0][idx]

            self.label_cnn_pred.config(text=" | ".join([f"{k}: {v}" for k, v in texts.items()]))
            self.canvas_conf.delete("all")
            for i, key in enumerate(["MLP", "CNN", "Hybrid"]):
                x0, y0 = 10, i * 40 + 10
                self.canvas_conf.create_rectangle(x0, y0, x0 + int(confs[key] * 200), y0 + 20, fill="lime")
                self.canvas_conf.create_text(230, y0 + 10, text=f"{key}: {confs[key]*100:.1f}%", anchor="w")

            imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            self.canvas_video.imgtk = imgtk
            self.canvas_video.configure(image=imgtk)

        if self.current_frame == "Compare":
            self.after(10, self.update_cnn_mlp)

    # ---------- Upload ----------
    def create_upload_frame(self):
        frame = ttk.Frame(self.container)
        ttk.Label(frame, text="Upload Image Predictor", font=("Helvetica", 22, "bold")).pack(pady=10)
        self.model_choice = ttk.StringVar(value="Hybrid")

        opt_frame = ttk.Frame(frame)
        opt_frame.pack(pady=10)
        for m in ["MLP", "CNN", "Hybrid"]:
            ttk.Radiobutton(opt_frame, text=m, variable=self.model_choice, value=m).pack(side=LEFT, padx=10)

        ttk.Button(frame, text="Upload Image", bootstyle=PRIMARY, command=self.upload_image).pack(pady=10)
        self.label_upload_pred = ttk.Label(frame, text="Prediction: None", font=("Helvetica", 18))
        self.label_upload_pred.pack(pady=5)
        self.canvas_upload = ttk.Label(frame)
        self.canvas_upload.pack()
        self.frames["Upload"] = frame

    def upload_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if not path:
            return

        img = cv2.imread(path)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # ✅ Compatible with all Mediapipe versions
        with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands_upload:
            results = hands_upload.process(rgb)
            pred_text = "No hand detected"
            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(rgb, hand, mp_hands.HAND_CONNECTIONS)
                landmarks = [coord for lm in hand.landmark for coord in (lm.x, lm.y, lm.z)]
                arr = np.array(landmarks).reshape(1, -1)
                choice = self.model_choice.get()
                if choice == "MLP":
                    pred = mlp_model.predict(arr, verbose=0)
                elif choice == "CNN":
                    pred = cnn_model.predict(np.expand_dims(arr, axis=2), verbose=0)
                else:
                    pred = hybrid_model.predict(np.expand_dims(arr, axis=2), verbose=0)
                idx = np.argmax(pred)
                conf = pred[0][idx]
                pred_text = f"{letter_encoder.classes_[idx]} ({conf*100:.1f}%)"

        self.label_upload_pred.config(text=f"Prediction: {pred_text}")
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self.canvas_upload.imgtk = imgtk
        self.canvas_upload.configure(image=imgtk)

    # ---------- Navigation ----------
    def show_hybrid(self):
        self.show_frame("Hybrid")
        self.start_camera()
        self.update_hybrid()

    def show_cnn_mlp(self):
        self.show_frame("Compare")
        self.start_camera()
        self.update_cnn_mlp()

    def show_upload(self):
        self.show_frame("Upload")
        self.stop_camera()

    def start_camera(self):
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

    def stop_camera(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.cap = None


# ---------- Run ----------
if __name__ == "__main__":
    app = ASLApp()
    app.mainloop()
