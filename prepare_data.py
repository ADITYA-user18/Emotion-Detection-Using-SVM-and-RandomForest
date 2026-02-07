import os
import cv2
import numpy as np

from utils import get_face_landmarks

# Path to dataset directory
# Folder structure:
# data/
#   angry/
#   happy/
#   sad/
#   surprised/
data_dir = './data'

# List to store all feature vectors + labels
output = []

# Loop through each emotion folder
# enumerate assigns numeric labels (0, 1, 2, ...)
for emotion_indx, emotion in enumerate(sorted(os.listdir(data_dir))):

    # Loop through all images in the emotion folder
    for image_path_ in os.listdir(os.path.join(data_dir, emotion)):

        # Full path to the image
        image_path = os.path.join(data_dir, emotion, image_path_)

        # Read image using OpenCV
        image = cv2.imread(image_path)

        # Extract facial landmarks (468 × 3 = 1404 features)
        face_landmarks = get_face_landmarks(image)

        # Use only images where a full face is detected
        if len(face_landmarks) == 1404:

            # Append emotion label at the end
            face_landmarks.append(int(emotion_indx))

            # Add to dataset
            output.append(face_landmarks)

# Save dataset to a text file
# Each row = features + label
np.savetxt('data.txt', np.asarray(output))
