import cv2
import mediapipe as mp


def get_face_landmarks(image, draw=False, static_image_mode=True):
    """Detects facial landmarks using MediaPipe FaceMesh and
    returnsmalized feature vector for ML classification.
    """

    # Convert image from BGR (OpenCV format) to RGB (MediaPipe format)
    image_input_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Initialize FaceMesh model
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static_image_mode,  # True for images, False for video
        max_num_faces=1,                       # Detect only one face
        min_detection_confidence=0.5
    )

    # Process the image and detect facial landmarks
    results = face_mesh.process(image_input_rgb)

    # List to store final feature vector
    image_landmarks = []

    # Proceed only if a face is detected
    if results.multi_face_landmarks:

        # Optional: draw face landmarks on image
        if draw:
            mp_drawing = mp.solutions.drawing_utils
            drawing_spec = mp_drawing.DrawingSpec(thickness=2, circle_radius=1)

            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=results.multi_face_landmarks[0],
                connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )

        # Get landmarks of the first detected face
        face_landmarks = results.multi_face_landmarks[0].landmark

        # Separate x, y, z coordinates
        xs_, ys_, zs_ = [], [], []

        for landmark in face_landmarks:
            xs_.append(landmark.x)
            ys_.append(landmark.y)
            zs_.append(landmark.z)

        # Normalize landmarks to make them position-independent
        for i in range(len(xs_)):
            image_landmarks.append(xs_[i] - min(xs_))
            image_landmarks.append(ys_[i] - min(ys_))
            image_landmarks.append(zs_[i] - min(zs_))

    # Return feature vector (468 landmarks × 3 = 1404 features)
    return image_landmarks