# facial_expression.py
import cv2
import dlib
import numpy as np
from imutils import face_utils
from scipy.ndimage import zoom
from scipy.spatial import distance
from tensorflow.keras.models import load_model

# Load model and facial landmarks predictor
model = load_model("video.h5")  # Ensure you have the model file
predictor_landmarks = dlib.shape_predictor("face_landmarks.dat")
face_detect = dlib.get_frontal_face_detector()

# Emotion labels
emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear


def process_video(video_option):
    cap = cv2.VideoCapture(video_option)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = face_detect(gray, 1)

        for (i, rect) in enumerate(rects):
            shape = predictor_landmarks(gray, rect)
            shape = face_utils.shape_to_np(shape)

            (x, y, w, h) = face_utils.rect_to_bb(rect)
            face = gray[y:y + h, x:x + w]

            try:
                face = zoom(face, (48 / face.shape[0], 48 / face.shape[1]))
                face = face.astype(np.float32)
                face /= (face.max() + 1e-7)  # Prevent division by zero
                face = np.reshape(face.flatten(), (1, 48, 48, 1))

                prediction = model.predict(face)
                prediction_result = np.argmax(prediction)

                # Draw rectangle around face and put emotion label
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, emotions[prediction_result], (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            except Exception as e:
                print(f"Error processing face: {e}")
                continue

        cv2.imshow('Video', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
