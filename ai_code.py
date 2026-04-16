import cv2
import dlib
import numpy as np
from imutils import face_utils
from scipy.ndimage import zoom
from scipy.spatial import distance
from tensorflow.keras.saving import load_model
from flask import Flask, render_template, Response

app = Flask(__name__)

global shape_x
global shape_y
global input_shape
global n_classes

shape_x = 48
shape_y = 48
input_shape = (shape_x, shape_y, 1)
n_classes = 7

# Load the model and other necessary configurations
model = load_model("video.h5")
face_detect = dlib.get_frontal_face_detector()
predictor_landmarks = dlib.shape_predictor("face_landmarks.dat")


# Eye Aspect Ratio function
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear


# Generate frames for the video stream
def gen_frames():
    video_capture = cv2.VideoCapture(0)

    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    while True:
        ret, frame = video_capture.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = face_detect(gray, 1)

            for (i, rect) in enumerate(rects):
                shape = predictor_landmarks(gray, rect)
                shape = face_utils.shape_to_np(shape)
                (x, y, w, h) = face_utils.rect_to_bb(rect)
                face = gray[y:y + h, x:x + w]

                try:
                    face = zoom(face, (shape_x / face.shape[0], shape_y / face.shape[1]))
                except:
                    break
                face = face.astype(np.float32)
                face /= float(face.max())
                face = np.reshape(face.flatten(), (1, 48, 48, 1))

                prediction = model.predict(face)
                prediction_result = np.argmax(prediction)

                # Draw the rectangle around face
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Add emotion labels
                emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
                cv2.putText(frame, emotion_labels[prediction_result], (x + w - 10, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Encode frame in JPEG format for streaming
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
        else:
            break

    video_capture.release()


# Serve the webcam feed
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)
