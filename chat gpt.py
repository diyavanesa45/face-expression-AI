import cv2
import dlib
import numpy as np
from imutils import face_utils
from scipy.ndimage import zoom
from scipy.spatial import distance
from tensorflow.keras.saving import load_model

# Global variables
shape_x = 48
shape_y = 48
input_shape = (shape_x, shape_y, 1)
n_classes = 7


# Function to calculate Eye Aspect Ratio
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear


# Function to detect faces in a frame
def detect_face(frame):
    # Load the Haar cascade for face detection
    cascPath = "face_landmarks.dat"
    faceCascade = cv2.CascadeClassifier(cascPath)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = faceCascade.detectMultiScale(gray, scaleFactor=1.1,
                                                  minNeighbors=6,
                                                  minSize=(shape_x, shape_y),
                                                  flags=cv2.CASCADE_SCALE_IMAGE)
    coord = []

    for (x, y, w, h) in detected_faces:
        if w > 100:  # Only consider larger faces
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 1)
            coord.append([x, y, w, h])

    return gray, detected_faces, coord


# Function to extract and preprocess face features
def extract_face_features(faces, offset_coefficients=(0.075, 0.05)):
    gray = faces[0]
    detected_face = faces[1]
    new_face = []

    for det in detected_face:
        x, y, w, h = det

        horizontal_offset = np.int(np.floor(offset_coefficients[0] * w))
        vertical_offset = np.int(np.floor(offset_coefficients[1] * h))

        extracted_face = gray[y + vertical_offset:y + h, x + horizontal_offset:x - horizontal_offset + w]

        new_extracted_face = zoom(extracted_face,
                                  (shape_x / extracted_face.shape[0], shape_y / extracted_face.shape[1]))
        new_extracted_face = new_extracted_face.astype(np.float32)
        new_extracted_face /= float(new_extracted_face.max() + 1e-7)  # Prevent division by zero

        new_face.append(new_extracted_face)

    return new_face


def show_webcam():
    # Load the model and face detector
    try:
        model = load_model("../video.h5")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    face_detect = dlib.get_frontal_face_detector()
    predictor_landmarks = dlib.shape_predictor("face_landmarks.dat")

    # Choose input source: webcam or video file
    source = input("Enter 'w' for webcam or video file path: ")
    if source.lower() == 'w':
        video_capture = cv2.VideoCapture(0)  # Use webcam
    else:
        video_capture = cv2.VideoCapture(source)  # Use video file

    if not video_capture.isOpened():
        print("Error: Could not open video source.")
        return

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = face_detect(gray, 1)

        for (i, rect) in enumerate(rects):
            shape = predictor_landmarks(gray, rect)
            shape = face_utils.shape_to_np(shape)

            # Debugging: print the shape array to understand its content
            print("Detected landmarks shape:", shape.shape)
            print("Landmark points:", shape)

            (x, y, w, h) = face_utils.rect_to_bb(rect)
            face = gray[y:y + h, x:x + w]

            try:
                face = zoom(face, (shape_x / face.shape[0], shape_y / face.shape[1]))
                face = face.astype(np.float32)
                face /= float(face.max() + 1e-7)  # Prevent division by zero
                face = np.reshape(face.flatten(), (1, 48, 48, 1))

                prediction = model.predict(face)
                prediction_result = np.argmax(prediction)
            except Exception as e:
                print(f"Error processing face: {e}")
                continue  # Skip to next face if there's an error

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Face #{i + 1}", (x - 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Display prediction results
            emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
            for idx, emotion in enumerate(emotions):
                cv2.putText(frame, f"{emotion}: {round(prediction[0][idx], 3)}", (40, 140 + 20 * idx + 180 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # Display the dominant emotion
            cv2.putText(frame, emotions[prediction_result], (x + w - 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
            (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
            # Eye Aspect Ratio calculations (check if landmarks are available)
            if shape.shape[0] >= 68:  # Ensure we have enough landmarks (dlib's 68 points model)
                leftEye = shape[lStart:lEnd]

                rightEye = shape[rStart:rEnd]

                leftEAR = eye_aspect_ratio(leftEye)
                rightEAR = eye_aspect_ratio(rightEye)
                ear = (leftEAR + rightEAR) / 2.0

                # Optionally draw the eye contours for visualization
                # cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
                # cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)
            else:
                print("Insufficient landmarks detected.")

        cv2.putText(frame, 'Number of Faces: ' + str(len(rects)), (40, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow('Video', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    show_webcam()
