from flask import Flask, render_template, Response
import cv2
from deepface import DeepFace

app = Flask(__name__)

# Open Webcam
camera = cv2.VideoCapture(0)

# Set resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Emojis
emoji_dict = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😠",
    "surprise": "😲",
    "fear": "😨",
    "neutral": "😐",
    "disgust": "🤢"
}


def generate_frames():

    while True:

        success, frame = camera.read()

        if not success:
            break

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )

        # Loop through all faces
        for (x, y, w, h) in faces:

            # Draw face rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 255),
                3
            )

            # Crop face
            face = frame[y:y+h, x:x+w]

            try:

                # Analyze face emotion
                result = DeepFace.analyze(
                    face,
                    actions=['emotion'],
                    enforce_detection=False,
                    detector_backend='opencv'
                )

                # Get emotion
                emotion = result[0]['dominant_emotion']

                # Confidence score
                confidence = result[0]['emotion'][emotion]

                # Emoji
                emoji = emoji_dict.get(emotion, "")

                # Display text
                text = f'{emotion.upper()} {emoji} ({confidence:.1f}%)'

                cv2.putText(
                    frame,
                    text,
                    (x, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2
                )

            except Exception as e:
                print(e)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


if __name__ == "__main__":
    app.run(debug=True)
    