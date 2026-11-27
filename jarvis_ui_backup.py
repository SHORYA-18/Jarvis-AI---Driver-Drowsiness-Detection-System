import cv2
import mediapipe as mp
import customtkinter as ctk
import tkinter as tk
from PIL import Image
from scipy.spatial import distance
from datetime import datetime
import time
import pygame


# =========================================================
# SETTINGS
# =========================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG = "#05080D"
PANEL = "#0A111A"
PANEL_2 = "#0D1722"

CYAN = "#00D9FF"
CYAN_DARK = "#063B4A"

GREEN = "#00FF88"
RED = "#FF304F"
YELLOW = "#FFD600"

WHITE = "#EAF7FF"
GREY = "#78909C"

# OpenCV BGR colors
CV_GREEN = (0, 255, 0)
CV_RED = (0, 0, 255)
CV_YELLOW = (0, 255, 255)
CV_CYAN = (255, 255, 0)

EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 20

counter = 0
alarm_on = False
blink_count = 0
previous_eye_closed = False

start_time = time.time()
last_time = time.time()


# =========================================================
# PYGAME ALARM
# =========================================================

try:
    pygame.mixer.init()
    pygame.mixer.music.load("alarm.wav")
    alarm_ready = True
    print("Alarm loaded successfully.")

except Exception as e:
    print("Alarm error:", e)
    alarm_ready = False


# =========================================================
# MEDIAPIPE
# =========================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# =========================================================
# EYE LANDMARKS
# =========================================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# =========================================================
# EAR FUNCTION
# =========================================================

def eye_aspect_ratio(eye):

    A = distance.euclidean(
        eye[1],
        eye[5]
    )

    B = distance.euclidean(
        eye[2],
        eye[4]
    )

    C = distance.euclidean(
        eye[0],
        eye[3]
    )

    return (A + B) / (2.0 * C)


# =========================================================
# MAIN WINDOW
# =========================================================

app = ctk.CTk()

app.title(
    "JARVIS AI - Driver Drowsiness Detection System"
)

app.geometry("1400x800")

app.minsize(
    1100,
    650
)

app.configure(
    fg_color=BG
)


# =========================================================
# HEADER
# =========================================================

header = ctk.CTkFrame(
    app,
    height=70,
    corner_radius=0,
    fg_color="#071019",
    border_width=1,
    border_color=CYAN_DARK
)

header.pack(
    fill="x",
    padx=12,
    pady=(12, 0)
)

header.pack_propagate(False)


title = ctk.CTkLabel(
    header,
    text="◉  JARVIS AI",
    font=("Arial", 26, "bold"),
    text_color=CYAN
)

title.pack(
    side="left",
    padx=25
)


subtitle = ctk.CTkLabel(
    header,
    text="DRIVER DROWSINESS DETECTION SYSTEM",
    font=("Arial", 14, "bold"),
    text_color=WHITE
)

subtitle.pack(
    side="left",
    padx=10
)


live_label = ctk.CTkLabel(
    header,
    text="● LIVE",
    font=("Arial", 15, "bold"),
    text_color=GREEN
)

live_label.pack(
    side="right",
    padx=25
)


time_label = ctk.CTkLabel(
    header,
    text="00:00:00",
    font=("Consolas", 14),
    text_color=WHITE
)

time_label.pack(
    side="right",
    padx=10
)


# =========================================================
# MAIN AREA
# =========================================================

main_frame = ctk.CTkFrame(
    app,
    fg_color=BG,
    corner_radius=0
)

main_frame.pack(
    fill="both",
    expand=True,
    padx=12,
    pady=12
)


# =========================================================
# LEFT PANEL
# =========================================================

left_panel = ctk.CTkFrame(
    main_frame,
    width=220,
    fg_color=PANEL,
    corner_radius=12,
    border_width=1,
    border_color=CYAN_DARK
)

left_panel.pack(
    side="left",
    fill="y",
    padx=(0, 10)
)

left_panel.pack_propagate(False)


left_title = ctk.CTkLabel(
    left_panel,
    text="SYSTEM STATUS",
    font=("Arial", 17, "bold"),
    text_color=CYAN
)

left_title.pack(
    pady=(25, 20)
)


# =========================================================
# STATUS CARD FUNCTION
# =========================================================

def create_status(parent, name, value, color):

    frame = ctk.CTkFrame(
        parent,
        fg_color=PANEL_2,
        corner_radius=8,
        height=55
    )

    frame.pack(
        fill="x",
        padx=15,
        pady=6
    )

    frame.pack_propagate(False)

    name_label = ctk.CTkLabel(
        frame,
        text=name,
        font=("Arial", 10),
        text_color=GREY
    )

    name_label.pack(
        anchor="w",
        padx=12,
        pady=(6, 0)
    )

    value_label = ctk.CTkLabel(
        frame,
        text=value,
        font=("Arial", 13, "bold"),
        text_color=color
    )

    value_label.pack(
        anchor="w",
        padx=12
    )

    return value_label


# =========================================================
# LEFT STATUS
# =========================================================

camera_status = create_status(
    left_panel,
    "CAMERA",
    "● STARTING",
    CYAN
)


face_status = create_status(
    left_panel,
    "FACE",
    "● WAITING",
    GREY
)


eyes_status = create_status(
    left_panel,
    "EYES",
    "● WAITING",
    GREY
)


alarm_status = create_status(
    left_panel,
    "ALARM",
    "● OFF",
    GREY
)


# =========================================================
# ALERT BOX
# =========================================================

alert_box = ctk.CTkFrame(
    left_panel,
    fg_color="#071C17",
    corner_radius=10,
    border_width=1,
    border_color=GREEN
)

alert_box.pack(
    fill="x",
    padx=15,
    pady=25
)


alert_text = ctk.CTkLabel(
    alert_box,
    text="SYSTEM SAFE",
    font=("Arial", 15, "bold"),
    text_color=GREEN
)

alert_text.pack(
    pady=18
)


# =========================================================
# CENTER PANEL
# =========================================================

center_panel = ctk.CTkFrame(
    main_frame,
    fg_color=PANEL,
    corner_radius=12,
    border_width=1,
    border_color=CYAN_DARK
)

center_panel.pack(
    side="left",
    fill="both",
    expand=True,
    padx=5
)


camera_title = ctk.CTkLabel(
    center_panel,
    text="◉  LIVE CAMERA FEED",
    font=("Arial", 17, "bold"),
    text_color=CYAN
)

camera_title.pack(
    anchor="w",
    padx=20,
    pady=(20, 10)
)


# =========================================================
# CAMERA BOX
# =========================================================

camera_box = ctk.CTkFrame(
    center_panel,
    fg_color="#020509",
    corner_radius=12,
    border_width=2,
    border_color=CYAN
)

camera_box.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=(0, 15)
)


camera_label = ctk.CTkLabel(
    camera_box,
    text="INITIALIZING CAMERA...",
    font=("Consolas", 18, "bold"),
    text_color=CYAN
)

camera_label.pack(
    expand=True
)


# =========================================================
# CAMERA STATUS
# =========================================================

camera_status_label = ctk.CTkLabel(
    center_panel,
    text="STATUS : INITIALIZING",
    font=("Arial", 19, "bold"),
    text_color=CYAN
)

camera_status_label.pack(
    pady=(0, 20)
)


# =========================================================
# RIGHT PANEL
# =========================================================

right_panel = ctk.CTkFrame(
    main_frame,
    width=235,
    fg_color=PANEL,
    corner_radius=12,
    border_width=1,
    border_color=CYAN_DARK
)

right_panel.pack(
    side="right",
    fill="y",
    padx=(10, 0)
)

right_panel.pack_propagate(False)


analytics_title = ctk.CTkLabel(
    right_panel,
    text="LIVE ANALYTICS",
    font=("Arial", 17, "bold"),
    text_color=CYAN
)

analytics_title.pack(
    pady=(25, 20)
)


ear_value = create_status(
    right_panel,
    "EAR VALUE",
    "--",
    CYAN
)


blink_value = create_status(
    right_panel,
    "BLINK COUNT",
    "0",
    WHITE
)


confidence_value = create_status(
    right_panel,
    "FACE STATUS",
    "--",
    CYAN
)


fps_value = create_status(
    right_panel,
    "FPS",
    "--",
    GREEN
)


session_value = create_status(
    right_panel,
    "SESSION TIME",
    "00:00",
    WHITE
)
# =========================================================
# LIVE EAR GRAPH
# =========================================================

ear_history = []

graph_title = ctk.CTkLabel(
    right_panel,
    text="EAR TREND",
    font=("Arial", 12, "bold"),
    text_color=CYAN
)

graph_title.pack(
    anchor="w",
    padx=15,
    pady=(10, 5)
)

graph_canvas = tk.Canvas(
    right_panel,
    width=205,
    height=130,
    bg="#020509",
    highlightthickness=1,
    highlightbackground=CYAN_DARK
)

graph_canvas.pack(
    padx=15,
    pady=(0, 10)
)


def update_ear_graph(current_ear):

    # Store latest EAR
    if current_ear > 0:
        ear_history.append(current_ear)
    else:
        ear_history.append(None)

    # Keep only latest 60 values
    if len(ear_history) > 60:
        ear_history.pop(0)

    graph_canvas.delete("all")

    graph_width = 205
    graph_height = 130

    # -----------------------------
    # Background grid
    # -----------------------------

    for y in [20, 45, 70, 95, 120]:

        graph_canvas.create_line(
            0,
            y,
            graph_width,
            y,
            fill="#10202B"
        )

    # -----------------------------
    # EAR threshold line
    # -----------------------------

    threshold_y = graph_height - (EAR_THRESHOLD / 0.5) * graph_height

    graph_canvas.create_line(
        0,
        threshold_y,
        graph_width,
        threshold_y,
        fill="#FF304F",
        dash=(5, 3)
    )

    graph_canvas.create_text(
        5,
        threshold_y - 8,
        text="THRESHOLD",
        anchor="w",
        fill="#FF304F",
        font=("Arial", 7, "bold")
    )

    # -----------------------------
    # Draw EAR line
    # -----------------------------

    points = []

    for i, value in enumerate(ear_history):

        if value is None:
            continue

        x = (i / 59) * (graph_width - 10) + 5

        # EAR range 0.0 - 0.5
        value = max(0.0, min(value, 0.5))

        y = graph_height - (value / 0.5) * graph_height

        points.append((x, y))

    # Draw line
    if len(points) >= 2:

        for i in range(len(points) - 1):

            graph_canvas.create_line(
                points[i][0],
                points[i][1],
                points[i + 1][0],
                points[i + 1][1],
                fill="#00D9FF",
                width=2
            )

    # Latest point
    if points:

        x, y = points[-1]

        graph_canvas.create_oval(
            x - 3,
            y - 3,
            x + 3,
            y + 3,
            fill="#00FF88",
            outline=""
        )

# =========================================================
# BOTTOM BAR
# =========================================================

bottom = ctk.CTkFrame(
    app,
    height=50,
    fg_color="#071019",
    corner_radius=10,
    border_width=1,
    border_color=CYAN_DARK
)

bottom.pack(
    fill="x",
    padx=12,
    pady=(0, 12)
)

bottom.pack_propagate(False)


bottom_text = ctk.CTkLabel(
    bottom,
    text="JARVIS AI  |  AI POWERED DRIVER MONITORING  |  SYSTEM READY",
    font=("Consolas", 12, "bold"),
    text_color=GREY
)

bottom_text.pack(
    side="left",
    padx=20
)


developer = ctk.CTkLabel(
    bottom,
    text="B.Tech CSE (AI & ML)  |  NIET",
    font=("Arial", 12, "bold"),
    text_color=CYAN
)

developer.pack(
    side="right",
    padx=20
)


# =========================================================
# WEBCAM
# =========================================================

cap = cv2.VideoCapture(0)

if cap.isOpened():

    camera_status.configure(
        text="● ONLINE",
        text_color=GREEN
    )

else:

    camera_status.configure(
        text="● OFFLINE",
        text_color=RED
    )


# =========================================================
# UPDATE CAMERA
# =========================================================

def update_camera():

    global counter
    global alarm_on
    global blink_count
    global previous_eye_closed
    global last_time

    ret, frame = cap.read()

    if not ret:

        camera_status.configure(
            text="● CAMERA ERROR",
            text_color=RED
        )

        app.after(
            100,
            update_camera
        )

        return


    # -----------------------------------------------------
    # Mirror camera
    # -----------------------------------------------------

    frame = cv2.flip(
        frame,
        1
    )


    # -----------------------------------------------------
    # Frame dimensions
    # -----------------------------------------------------

    h, w, _ = frame.shape


    # -----------------------------------------------------
    # Convert BGR -> RGB
    # -----------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # -----------------------------------------------------
    # MediaPipe
    # -----------------------------------------------------

    results = face_mesh.process(
        rgb
    )


    # -----------------------------------------------------
    # Default values
    # -----------------------------------------------------

    status = "NO FACE"
    status_color = CV_YELLOW
    ear = 0.0


    # =====================================================
    # FACE DETECTED
    # =====================================================

    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]


        face_status.configure(
            text="● DETECTED",
            text_color=GREEN
        )


        # -------------------------------------------------
        # Eye points
        # -------------------------------------------------

        left_eye = []
        right_eye = []


        # -------------------------------------------------
        # LEFT EYE
        # -------------------------------------------------

        for idx in LEFT_EYE:

            x = int(
                face_landmarks.landmark[idx].x * w
            )

            y = int(
                face_landmarks.landmark[idx].y * h
            )

            left_eye.append(
                (x, y)
            )

            cv2.circle(
                frame,
                (x, y),
                2,
                (0, 255, 0),
                -1
            )


        # -------------------------------------------------
        # RIGHT EYE
        # -------------------------------------------------

        for idx in RIGHT_EYE:

            x = int(
                face_landmarks.landmark[idx].x * w
            )

            y = int(
                face_landmarks.landmark[idx].y * h
            )

            right_eye.append(
                (x, y)
            )

            cv2.circle(
                frame,
                (x, y),
                2,
                (0, 255, 0),
                -1
            )


        # =================================================
        # EAR CALCULATION
        # =================================================

        leftEAR = eye_aspect_ratio(
            left_eye
        )

        rightEAR = eye_aspect_ratio(
            right_eye
        )

        ear = (
            leftEAR +
            rightEAR
        ) / 2.0


        # Update EAR UI

        ear_value.configure(
            text=f"{ear:.2f}"
        )
        update_ear_graph(ear)


        # =================================================
        # EYE STATUS
        # =================================================

        if ear < EAR_THRESHOLD:

            counter += 1

            status = "EYES CLOSED"
            status_color = CV_RED


            eyes_status.configure(
                text="● CLOSED",
                text_color=RED
            )


            # Blink count

            if not previous_eye_closed:

                blink_count += 1

                blink_value.configure(
                    text=str(blink_count)
                )

            previous_eye_closed = True


            # =================================================
            # DROWSINESS
            # =================================================

            if counter >= CLOSED_FRAMES:

                status = "DROWSINESS DETECTED"
                status_color = CV_RED


                alarm_status.configure(
                    text="● ALARM ON",
                    text_color=RED
                )


                alert_box.configure(
                    fg_color="#25070B",
                    border_color=RED
                )


                alert_text.configure(
                    text="⚠ DROWSINESS ALERT",
                    text_color=RED
                )


                camera_status_label.configure(
                    text="⚠ DROWSINESS DETECTED!",
                    text_color=RED
                )


                # Start alarm

                if not alarm_on:

                    alarm_on = True

                    if alarm_ready:

                        pygame.mixer.music.play(
                            loops=-1
                        )


        # =================================================
        # EYES OPEN
        # =================================================

        else:

            counter = 0

            previous_eye_closed = False

            status = "EYES OPEN"
            status_color = CV_GREEN


            eyes_status.configure(
                text="● OPEN",
                text_color=GREEN
            )


            alarm_status.configure(
                text="● OFF",
                text_color=GREY
            )


            alert_box.configure(
                fg_color="#071C17",
                border_color=GREEN
            )


            alert_text.configure(
                text="SYSTEM SAFE",
                text_color=GREEN
            )


            camera_status_label.configure(
                text="STATUS : EYES OPEN ✓",
                text_color=GREEN
            )


            # Stop alarm

            if alarm_on:

                alarm_on = False

                if alarm_ready:

                    pygame.mixer.music.stop()


        confidence_value.configure(
            text="● TRACKING",
            text_color=GREEN
        )


    # =====================================================
    # NO FACE
    # =====================================================

    else:

        face_status.configure(
            text="● NOT DETECTED",
            text_color=RED
        )


        eyes_status.configure(
            text="● UNKNOWN",
            text_color=GREY
        )


        confidence_value.configure(
            text="--",
            text_color=GREY
        )


        counter = 0

        previous_eye_closed = False


        camera_status_label.configure(
            text="STATUS : FACE NOT DETECTED",
            text_color=YELLOW
        )


    # =====================================================
    # HUD TEXT ON CAMERA
    # =====================================================

    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )


    # =====================================================
    # FPS
    # =====================================================

    current_time = time.time()

    fps = int(
        1 / max(
            current_time - last_time,
            0.001
        )
    )

    last_time = current_time


    fps_value.configure(
        text=str(fps)
    )


    # =====================================================
    # CONVERT FRAME FOR CUSTOMTKINTER
    # =====================================================

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    img = Image.fromarray(
        frame_rgb
    )


    # Get camera box dimensions

    width = camera_box.winfo_width()
    height = camera_box.winfo_height()


    if width > 50 and height > 50:

        img.thumbnail(
            (
                width - 10,
                height - 10
            )
        )


        ctk_img = ctk.CTkImage(
            light_image=img,
            dark_image=img,
            size=img.size
        )


        camera_label.configure(
            image=ctk_img,
            text=""
        )


        camera_label.image = ctk_img


    # =====================================================
    # CAMERA ACTIVE
    # =====================================================

    camera_status.configure(
        text="● CAMERA ACTIVE",
        text_color=GREEN
    )


    # =====================================================
    # RUN AGAIN
    # =====================================================

    app.after(
        15,
        update_camera
    )


# =========================================================
# CLOCK
# =========================================================

def update_time():

    now = datetime.now()


    time_label.configure(
        text=now.strftime("%H:%M:%S")
    )


    elapsed = int(
        time.time() - start_time
    )


    minutes = elapsed // 60
    seconds = elapsed % 60


    session_value.configure(
        text=f"{minutes:02d}:{seconds:02d}"
    )


    app.after(
        1000,
        update_time
    )


# =========================================================
# CLOSE APP
# =========================================================

def close_app():

    global alarm_on

    alarm_on = False


    if alarm_ready:

        pygame.mixer.music.stop()
        pygame.mixer.quit()


    cap.release()

    face_mesh.close()

    app.destroy()


app.protocol(
    "WM_DELETE_WINDOW",
    close_app
)


# =========================================================
# START
# =========================================================

update_time()

update_camera()

app.mainloop()