# create_word_label_encoder.py

import pickle

# Load processed_data.pkl
with open("processed_data.pkl", "rb") as f:
    data = pickle.load(f)

# Extract label classes
classes = data["label_encoder"]

# Save as pickle
with open("word_label_encoder.pkl", "wb") as f:
    pickle.dump(classes, f)

print("✅ word_label_encoder.pkl created with classes:")
print(classes)
