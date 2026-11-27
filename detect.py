import cv2
import mediapipe as mp
import pygame
import threading
from scipy.spatial import distance

# -----------------------------
# Initialize Pygame
# -----------------------------
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")

# -----------------------------
# MediaPipe Face Mesh
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# Eye Landmark Indexes
# -----------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# -----------------------------
# EAR Function
# -----------------------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    return (A + B) / (2.0 * C)

# -----------------------------
# Constants
# -----------------------------
EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 20

counter = 0
alarm_on = False

# -----------------------------
# Alarm Function
# -----------------------------
def play_alarm():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.play()

# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    status = "NO FACE"
    color = (0, 255, 255)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            h, w, _ = frame.shape

            left_eye = []
            right_eye = []

            # Left Eye
            for idx in LEFT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)

                left_eye.append((x, y))
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Right Eye
            for idx in RIGHT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)

                right_eye.append((x, y))
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            leftEAR = eye_aspect_ratio(left_eye)
            rightEAR = eye_aspect_ratio(right_eye)

            ear = (leftEAR + rightEAR) / 2.0

            cv2.putText(
                frame,
                f"EAR : {ear:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # -----------------------------
            # Drowsiness Detection
            # -----------------------------
            if ear < EAR_THRESHOLD:

                counter += 1
                status = "EYES CLOSED"
                color = (0, 0, 255)

                if counter >= CLOSED_FRAMES:

                    cv2.putText(
                        frame,
                        "DROWSINESS DETECTED!",
                        (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3
                    )

                    if not alarm_on:
                        alarm_on = True
                        threading.Thread(
                            target=play_alarm,
                            daemon=True
                        ).start()

            else:

                counter = 0

                if alarm_on:
                    pygame.mixer.music.stop()

                alarm_on = False

                status = "EYES OPEN"
                color = (0, 255, 0)

            cv2.putText(
                frame,
                status,
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
pygame.mixer.quit()
cv2.destroyAllWindows()