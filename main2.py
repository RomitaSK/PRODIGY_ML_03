import os
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

dataset_path = "dataset"
categories = ["Cat", "Dog"]
MAX_IMAGES_PER_CLASS = 100   # 🔥 LIMIT (important)

def load_image(image_path):
    img = Image.open(image_path).convert("L")
    img = img.resize((32, 32))          # 🔥 smaller image
    img = np.array(img).flatten()
    img = img / 255.0
    return img

data = []
labels = []

for label, category in enumerate(categories):
    folder_path = os.path.join(dataset_path, category)
    count = 0
    for file in os.listdir(folder_path):
        if count >= MAX_IMAGES_PER_CLASS:
            break
        img_path = os.path.join(folder_path, file)
        try:
            data.append(load_image(img_path))
            labels.append(label)
            count += 1
        except (UnidentifiedImageError, OSError):
            pass
    print(f"{category} images loaded:", count)

X = np.array(data)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = SVC(kernel="linear")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=categories))
