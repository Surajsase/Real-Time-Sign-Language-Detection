import cv2
import pickle
import numpy as np
import mediapipe as mp
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
import pyttsx3

# ---------- Load Model ----------
try:
    hybrid_model = load_model("asl_cnn_mlp_classifier.h5")
    with open("letter_label_encoder.pkl", "rb") as f:
        letter_encoder = pickle.load(f)
    print("✅ Hybrid model and encoder loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model or encoder: {e}")
    exit()

# ---------- Mediapipe Setup ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6)

# ---------- Text-to-Speech ----------
engine = pyttsx3.init()
engine.setProperty('rate', 160)
engine.setProperty('volume', 0.9)

# ---------- App ----------
class SentenceBuilderApp(ttk.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("ASL Sentence Builder (Hybrid Model)")
        self.geometry("1100x700")
        self.configure(padx=10, pady=10)

        # Variables
        self.cap = None
        self.sentence = ""
        self.current_letter = ""
        self.last_letter = None

        # Title
        ttk.Label(self, text="🤖 ASL Sentence Builder", font=("Helvetica", 24, "bold"), bootstyle=PRIMARY).pack(pady=10)

        # Video Feed
        self.video_label = ttk.Label(self)
        self.video_label.pack(pady=10)

        # Prediction Labels
        self.pred_label = ttk.Label(self, text="Detected Letter: None", font=("Helvetica", 18))
        self.pred_label.pack(pady=5)

        self.sentence_label = ttk.Label(self, text="Sentence: ", font=("Helvetica", 20, "bold"), wraplength=800)
        self.sentence_label.pack(pady=5)

        # Buttons
        btn_frame = ttk.Frame(self)
        btn_frame.pack(pady=10)
        ttk.Button(btn_frame, text="🗣 Speak Sentence", bootstyle=SUCCESS, command=self.speak_sentence).pack(side=LEFT, padx=10)
        ttk.Button(btn_frame, text="⌫ Backspace", bootstyle=INFO, command=self.backspace).pack(side=LEFT, padx=10)
        ttk.Button(btn_frame, text="🧹 Clear", bootstyle=DANGER, command=self.clear_sentence).pack(side=LEFT, padx=10)
        ttk.Button(btn_frame, text="💾 Save", bootstyle=SECONDARY, command=self.save_sentence).pack(side=LEFT, padx=10)

        # Start Camera
        self.start_camera()
        self.update_video()

    # ---------- Camera ----------
    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("⚠️ Could not open webcam.")
            self.pred_label.config(text="Error: Webcam not detected")

    def stop_camera(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()

    # ---------- Video Update ----------
    def update_video(self):
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)
                letter = None

                if results.multi_hand_landmarks:
                    hand = results.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(rgb_frame, hand, mp_hands.HAND_CONNECTIONS)

                    # Landmark extraction
                    landmarks = [coord for lm in hand.landmark for coord in (lm.x, lm.y, lm.z)]
                    arr = np.expand_dims(np.array(landmarks).reshape(1, -1), axis=2)
                    pred = hybrid_model.predict(arr, verbose=0)
                    idx = np.argmax(pred)
                    conf = pred[0][idx]
                    letter = letter_encoder.classes_[idx]
                    self.pred_label.config(text=f"Detected Letter: {letter} ({conf*100:.1f}%)")

                    # Append letter to sentence (avoid repetition)
                    if conf > 0.8 and letter != self.last_letter:
                        self.sentence += letter
                        self.sentence_label.config(text=f"Sentence: {self.sentence}")
                        self.last_letter = letter

                # Update frame in GUI
                imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb_frame))
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)

        self.after(10, self.update_video)

    # ---------- Sentence Controls ----------
    def speak_sentence(self):
        if self.sentence.strip():
            engine.say(self.sentence)
            engine.runAndWait()

    def backspace(self):
        self.sentence = self.sentence[:-1]
        self.sentence_label.config(text=f"Sentence: {self.sentence}")

    def clear_sentence(self):
        self.sentence = ""
        self.sentence_label.config(text="Sentence: ")

    def save_sentence(self):
        if not self.sentence.strip():
            return
        with open("generated_sentence.txt", "a") as f:
            f.write(self.sentence + "\n")
        print("💾 Sentence saved!")
        self.sentence_label.config(text=f"Sentence: {self.sentence} (Saved!)")

    def __del__(self):
        self.stop_camera()

# ---------- Run ----------
if __name__ == "__main__":
    app = SentenceBuilderApp()
    app.mainloop()
