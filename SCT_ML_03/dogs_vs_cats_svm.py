import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

data = []
labels = []

categories = ["Cat", "Dog"]

img_size = 64

dataset_path = r"C:\Users\ADMIN\Downloads\kagglecatsanddogs_5340\PetImages"

for category in categories:

    path = os.path.join(dataset_path, category)

    label = categories.index(category)

    for img in os.listdir(path)[:500]:

        try:

            img_path = os.path.join(path, img)

            image = cv2.imread(img_path)

            image = cv2.resize(image, (img_size, img_size))

            image = image.flatten()

            data.append(image)

            labels.append(label)

        except:
            pass

X = np.array(data)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = SVC(kernel='linear')

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)