import pickle
import cv2
from utils import get_face_landmarks

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

# Choose model: "rf" or "svc"
MODEL_TYPE = "rf"   # change to "svc" if needed

# ⚠️ MUST match training labels order exactly
emotions = ['ANGRY', 'HAPPY', 'SAD', 'SURPRISED']

# Path to input image
IMAGE_PATH = "m.jpg"

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

if MODEL_TYPE == "rf":
    with open("rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    scaler = None

elif MODEL_TYPE == "svc":
    with open("svc_model.pkl", "rb") as f:
        model, scaler = pickle.load(f)

else:
    raise ValueError("Invalid MODEL_TYPE")

# --------------------------------------------------
# LOAD IMAGE
# --------------------------------------------------

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError("❌ Image not found")

# --------------------------------------------------
# EXTRACT FACE LANDMARKS
# --------------------------------------------------

face_landmarks = get_face_landmarks(
    image=image,
    draw=False,
    static_image_mode=True
)

if face_landmarks is None or len(face_landmarks) != 1404:
    raise ValueError("❌ Face not detected properly")

# Convert to 2D array (model expects this)
face_landmarks = [face_landmarks]

# Scale only for SVC
if scaler is not None:
    face_landmarks = scaler.transform(face_landmarks)

# --------------------------------------------------
# PREDICT EMOTION
# --------------------------------------------------

prediction = int(model.predict(face_landmarks)[0])

print("Predicted label:", prediction)
print("Total emotion classes:", len(emotions))

if prediction >= len(emotions):
    emotion = "UNKNOWN"
else:
    emotion = emotions[prediction]

print("Predicted Emotion:", emotion)

# --------------------------------------------------
# SHOW IMAGE WITH RESULT
# --------------------------------------------------

cv2.putText(
    image,
    emotion,
    (30, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.4,
    (0, 255, 0),
    3
)

cv2.imshow("Emotion Prediction", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
