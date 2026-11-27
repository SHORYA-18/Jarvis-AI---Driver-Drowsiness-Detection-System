import cv2
import tensorflow as tf
import numpy as np

# Load Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
print("Cascade Loaded:", not face_cascade.empty())

# Load Trained Model
model = tf.keras.models.load_model("models/drowsiness_model.keras")

print("Model Loaded Successfully!")

# Open Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        # Crop Face
        face = frame[y:y+h, x:x+w]

        # Resize according to training size
        face = cv2.resize(face, (64, 64))

        # Normalize
        face = face.astype("float32") / 255.0

        # Convert into batch
        face = np.expand_dims(face, axis=0)

        # Prediction
        prediction = model.predict(face, verbose=0)

        if prediction[0][0] > 0.5:
            label = "Opened"
            color = (0, 255, 0)
        else:
            label = "Closed"
            color = (0, 0, 255)

        # Draw Rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        # Show Prediction
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Driver Drowsiness Detection", frame)

    # Press Q to Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()