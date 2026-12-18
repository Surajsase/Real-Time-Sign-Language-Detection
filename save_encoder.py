import pickle
import numpy as np
from sklearn.preprocessing import LabelBinarizer

# Load dataset
with open("asl_landmarks.pkl", "rb") as f:
    data_dict = pickle.load(f)

y = np.array(data_dict['labels'])

# Fit encoder
label_encoder = LabelBinarizer()
label_encoder.fit(y)

# Save encoder as letter_label_encoder.pkl
with open("letter_label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("✅ letter_label_encoder.pkl saved with classes:", label_encoder.classes_)

