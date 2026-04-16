from flask import Flask, render_template, Response
import cv2
import numpy as np
from tensorflow.keras.saving import load_model
from imutils import face_utils
import dlib

app = Flask(__name__)
model = load_model("video.h5")
face_detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("face_landmarks.dat")


def generate_frames():  
    video_path = "129420-744370583_tiny.mp4"  # Replace with your video file path
    video_capture = cv2.VideoCapture(video_path)

    while True:
        success, frame = video_capture.read()
        if not success:
            video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop the video
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = face_detector(gray, 1)

        for rect in rects:
            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)

            (x, y, w, h) = face_utils.rect_to_bb(rect)
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, (48, 48))
            face = face.astype(np.float32) / 255.0
            face = np.reshape(face, (1, 48, 48, 1))

            prediction = model.predict(face)
            emotion = np.argmax(prediction)

            emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
            cv2.putText(frame, emotions[emotion], (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(debug=True)
