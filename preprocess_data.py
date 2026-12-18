import cv2
import mediapipe as mp
import os
import numpy as np
import pickle
from tqdm import tqdm

mp_hands = mp.solutions.hands

# ✅ Update this path to the folder that directly contains A, B, C... subfolders
DATA_DIR = DATA_DIR = r"D:\My_Datasets\asl_alphabet_data"
OUTPUT_FILE = "asl_landmarks.pkl"

with mp_hands.Hands(static_image_mode=True, max_num_hands=1) as hands:

    data = []
    labels = []
    
    
    if not os.path.isdir(DATA_DIR):
        print(f"❌ Error: Data directory not found at: {DATA_DIR}")
        print("👉 Please UNZIP your dataset and update DATA_DIR.")
    else:
        print("📂 Found inside DATA_DIR:", os.listdir(DATA_DIR))  # Debug line

        for label in os.listdir(DATA_DIR):
            folder_path = os.path.join(DATA_DIR, label)
            
            if not os.path.isdir(folder_path):
                continue  # Skip non-folder files (like README, .DS_Store)

            print(f"\nProcessing folder: {label}")
            
            for img_file in tqdm(os.listdir(folder_path), desc=f"Extracting landmarks for {label}"):
                img_path = os.path.join(folder_path, img_file)
                
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue

                img = cv2.imread(img_path)
                if img is None:
                    continue
                    
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = hands.process(img_rgb)

                if results.multi_hand_landmarks:
                    lm = []
                    for landmark in results.multi_hand_landmarks[0].landmark:
                        lm.extend([landmark.x, landmark.y, landmark.z])
                        
                    data.append(lm)
                    labels.append(label)

        # ✅ Save only if landmarks were extracted
        if data:
            with open(OUTPUT_FILE, "wb") as f:
                pickle.dump({"data": data, "labels": labels}, f)

            print("\n" + "="*50)
            print(f"✅ Landmarks extracted and saved to {OUTPUT_FILE}")
            print(f"📊 Total samples processed: {len(data)}")
            print("="*50)
        else:
            print("\n⚠️ No landmarks were successfully extracted.")
            print("👉 Check: Are your images actually showing hands?")
            print("👉 Path used:", DATA_DIR)
