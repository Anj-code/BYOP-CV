import cv2
from fer import FER

# Initialize emotion detector
detector = FER(mtcnn=True)

# Start webcam
cap = cv2.VideoCapture(0)

# Emotion colors
emotion_colors = {
    "happy": (0, 255, 0),
    "sad": (255, 0, 0),
    "angry": (0, 0, 255),
    "surprise": (0, 255, 255),
    "neutral": (200, 200, 200),
    "fear": (255, 0, 255),
    "disgust": (0, 128, 128)
}

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        continue

    # Resize frame (prevents errors)
    frame = cv2.resize(frame, (640, 480))

    try:
        # Detect emotions
        results = detector.detect_emotions(frame)

        for face in results:
            x, y, w, h = face["box"]
            emotions = face["emotions"]

            # Get highest emotion
            emotion = max(emotions, key=emotions.get)
            score = emotions[emotion]

            color = emotion_colors.get(emotion, (255, 255, 255))
            text = f"{emotion.upper()} ({score:.2f})"

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Draw label background
            cv2.rectangle(frame, (x, y - 30), (x + w, y), color, -1)

            # Put text
            cv2.putText(frame, text, (x + 5, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 2)

    except:
        pass  # Prevent crash

    # Title
    cv2.putText(frame, "Emotion Detection System",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)

    # Show window
    cv2.imshow("Emotion Detector", frame)

    # Exit key (ESC or q)
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

# Release everything
cap.release()
cv2.destroyAllWindows()