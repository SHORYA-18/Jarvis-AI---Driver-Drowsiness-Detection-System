import os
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
# JARVIS AI - DRIVER DROWSINESS DETECTION SYSTEM
# =========================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# =========================================================
# COLORS
# =========================================================

BG = "#03070C"
PANEL = "#071019"
PANEL_2 = "#0A141F"

CYAN = "#00D9FF"
CYAN_DARK = "#06465A"

GREEN = "#00FF88"
GREEN_DARK = "#073D2A"

RED = "#FF304F"
RED_DARK = "#3D0911"

YELLOW = "#FFD600"

WHITE = "#EAF7FF"
GREY = "#78909C"

CV_GREEN = (0, 255, 0)
CV_RED = (0, 0, 255)
CV_YELLOW = (0, 255, 255)


# =========================================================
# DETECTION SETTINGS
# ========================================================= 

EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 20

MAR_THRESHOLD = 0.60
YAWN_FRAMES = 8

BLINK_MIN_FRAMES = 2


# =========================================================
# GLOBAL VARIABLES
# =========================================================

counter = 0

alarm_on = False
blink_count = 0

yawn_count = 0
yawn_frames = 0
previous_yawning = False

blink_candidate = False
closed_frame_count = 0

start_time = time.time()
last_time = time.time()

monitoring = True

drowsiness_score = 0
max_ear = 0.0
alert_count = 0

ear_history = []


# =========================================================
# ALARM
# =========================================================

alarm_ready = False

try:

    pygame.mixer.init()

    alarm_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "alarm.wav"
    )

    if os.path.exists(alarm_path):

        pygame.mixer.music.load(alarm_path)

        alarm_ready = True

except Exception as e:

    print("Alarm error:", e)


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
# LANDMARKS
# =========================================================

LEFT_EYE = [
    33,
    160,
    158,
    133,
    153,
    144
]

RIGHT_EYE = [
    362,
    385,
    387,
    263,
    373,
    380
]

MOUTH = [
    61,
    291,
    13,
    14,
    78,
    308
]


# =========================================================
# EAR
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

    if C == 0:
        return 0.0

    return (A + B) / (2.0 * C)


# =========================================================
# MAR
# =========================================================

def mouth_aspect_ratio(mouth):

    vertical = distance.euclidean(
        mouth[2],
        mouth[3]
    )

    horizontal = distance.euclidean(
        mouth[0],
        mouth[1]
    )

    if horizontal == 0:
        return 0.0

    return vertical / horizontal


# =========================================================
# MAIN WINDOW
# =========================================================

app = ctk.CTk()

app.title(
    "JARVIS AI - Driver Drowsiness Detection System"
)

app.geometry("1360x760")

app.minsize(
    1100,
    650
)

app.configure(
    fg_color=BG
)


# =========================================================
# MAXIMIZE
# =========================================================

try:
    app.state("zoomed")
except Exception:
    pass


# =========================================================
# HEADER
# =========================================================

header = ctk.CTkFrame(

    app,

    height=58,

    fg_color="#050B12",

    corner_radius=8,

    border_width=1,

    border_color=CYAN_DARK
)

header.pack(
    fill="x",
    padx=10,
    pady=(7, 5)
)

header.pack_propagate(False)


ctk.CTkLabel(

    header,

    text="◉  JARVIS AI",

    font=("Arial", 24, "bold"),

    text_color=CYAN

).pack(
    side="left",
    padx=20
)


ctk.CTkLabel(

    header,

    text="DRIVER DROWSINESS DETECTION SYSTEM",

    font=("Arial", 13, "bold"),

    text_color=WHITE

).pack(
    side="left",
    padx=10
)


ctk.CTkLabel(

    header,

    text="● LIVE",

    font=("Arial", 13, "bold"),

    text_color=GREEN

).pack(
    side="right",
    padx=20
)


time_label = ctk.CTkLabel(

    header,

    text="00:00:00",

    font=("Consolas", 13, "bold"),

    text_color=WHITE
)

time_label.pack(
    side="right",
    padx=10
)


# =========================================================
# MAIN CONTENT
# =========================================================

main_area = ctk.CTkFrame(

    app,

    fg_color=BG,

    corner_radius=0
)

main_area.pack(

    fill="both",

    expand=True,

    padx=10,

    pady=2
)


main_area.grid_rowconfigure(
    0,
    weight=1
)

main_area.grid_rowconfigure(
    1,
    weight=0,
    minsize=115
)

main_area.grid_columnconfigure(
    0,
    weight=1
)


# =========================================================
# TOP DASHBOARD
# =========================================================

top = ctk.CTkFrame(

    main_area,

    fg_color=BG,

    corner_radius=0
)

top.grid(

    row=0,

    column=0,

    sticky="nsew",

    pady=(0, 5)
)


top.grid_columnconfigure(
    0,
    weight=0,
    minsize=300
)

top.grid_columnconfigure(
    1,
    weight=1
)

top.grid_columnconfigure(
    2,
    weight=0,
    minsize=255
)

top.grid_rowconfigure(
    0,
    weight=1
)


# =========================================================
# LEFT PANEL
# =========================================================

left_panel = ctk.CTkFrame(

    top,

    fg_color=PANEL,

    corner_radius=10,

    border_width=1,

    border_color=CYAN_DARK
)

left_panel.grid(

    row=0,

    column=0,

    sticky="nsew",

    padx=(0, 6)
)


ctk.CTkLabel(

    left_panel,

    text="SYSTEM STATUS",

    font=("Arial", 15, "bold"),

    text_color=CYAN

).pack(
    pady=(10, 7)
)


# =========================================================
# STATUS CARD
# =========================================================

def create_status(
    parent,
    name,
    value,
    color,
    height=42
):

    frame = ctk.CTkFrame(

        parent,

        fg_color=PANEL_2,

        corner_radius=7,

        height=height
    )

    frame.pack(

        fill="x",

        padx=9,

        pady=2
    )

    frame.pack_propagate(False)


    ctk.CTkLabel(

        frame,

        text=name,

        font=("Arial", 8),

        text_color=GREY

    ).pack(

        anchor="w",

        padx=9,

        pady=(4, 0)
    )


    value_label = ctk.CTkLabel(

        frame,

        text=value,

        font=("Arial", 10, "bold"),

        text_color=color
    )

    value_label.pack(

        anchor="w",

        padx=9,

        pady=(0, 1)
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

    corner_radius=8,

    border_width=1,

    border_color=GREEN,

    height=40
)

alert_box.pack(

    fill="x",

    padx=10,

    pady=(6, 4)
)

alert_box.pack_propagate(False)


alert_text = ctk.CTkLabel(

    alert_box,

    text="SYSTEM SAFE",

    font=("Arial", 12, "bold"),

    text_color=GREEN
)

alert_text.pack(
    expand=True
)


# =========================================================
# CONTROL FRAME
# =========================================================

control_frame = ctk.CTkFrame(

    left_panel,

    fg_color="transparent"
)

control_frame.pack(

    fill="x",

    padx=10,

    pady=2
)


# =========================================================
# DRIVER INFO
# =========================================================

driver_info = ctk.CTkFrame(

    left_panel,

    fg_color="#060D15",

    corner_radius=8,

    border_width=1,

    border_color=CYAN_DARK
)

driver_info.pack(

    fill="x",

    padx=8,

    pady=(7, 5)
)


ctk.CTkLabel(

    driver_info,

    text="DRIVER INFO",

    font=("Consolas", 11, "bold"),

    text_color=CYAN

).pack(

    anchor="w",

    padx=10,

    pady=(7, 3)
)


def driver_row(
    label,
    value,
    value_color=WHITE
):

    row = ctk.CTkFrame(

        driver_info,

        fg_color="transparent",

        height=20
    )

    row.pack(

        fill="x",

        padx=9,

        pady=1
    )


    ctk.CTkLabel(

        row,

        text=label,

        font=("Arial", 8),

        text_color=GREY

    ).pack(
        side="left"
    )


    ctk.CTkLabel(

        row,

        text=value,

        font=("Consolas", 8, "bold"),

        text_color=value_color

    ).pack(
        side="right"
    )


driver_row("ID", "DRIVER_01")
driver_row("STATUS", "ACTIVE", GREEN)
driver_row("MODE", "REAL TIME", CYAN)
driver_row("AI ENGINE", "JARVIS V2.1")


# =========================================================
# CENTER PANEL
# =========================================================

center_panel = ctk.CTkFrame(

    top,

    fg_color=PANEL,

    corner_radius=10,

    border_width=1,

    border_color=CYAN_DARK
)

center_panel.grid(

    row=0,

    column=1,

    sticky="nsew",

    padx=3
)


center_panel.grid_rowconfigure(0, weight=0)
center_panel.grid_rowconfigure(1, weight=1)
center_panel.grid_rowconfigure(2, weight=0)
center_panel.grid_rowconfigure(3, weight=0)

center_panel.grid_columnconfigure(
    0,
    weight=1
)


# =========================================================
# CAMERA TITLE
# =========================================================

ctk.CTkLabel(

    center_panel,

    text="◉  LIVE CAMERA FEED",

    font=("Arial", 15, "bold"),

    text_color=CYAN

).grid(

    row=0,

    column=0,

    pady=(9, 5)
)


# =========================================================
# CAMERA AREA
# =========================================================

camera_area = ctk.CTkFrame(

    center_panel,

    fg_color="#010407",

    corner_radius=10,

    border_width=2,

    border_color=CYAN
)

camera_area.grid(

    row=1,

    column=0,

    sticky="nsew",

    padx=12,

    pady=(0, 4)
)


camera_label = ctk.CTkLabel(

    camera_area,

    text="INITIALIZING CAMERA...",

    font=("Consolas", 16, "bold"),

    text_color=CYAN
)

camera_label.place(

    relx=0.5,

    rely=0.5,

    anchor="center"
)


# =========================================================
# CAMERA STATUS
# =========================================================

camera_status_label = ctk.CTkLabel(

    center_panel,

    text="STATUS : INITIALIZING",

    font=("Arial", 16, "bold"),

    text_color=CYAN
)

camera_status_label.grid(

    row=2,

    column=0,

    pady=(2, 5)
)


# =========================================================
# GAUGE CONTAINER
# =========================================================

gauge_frame = ctk.CTkFrame(

    center_panel,

    fg_color="transparent"
)

gauge_frame.grid(

    row=3,

    column=0,

    sticky="ew",

    padx=14,

    pady=(0, 8)
)


for i in range(3):

    gauge_frame.grid_columnconfigure(
        i,
        weight=1
    )


# =========================================================
# GAUGE FUNCTION
# =========================================================

def create_gauge(
    parent,
    title,
    value,
    value_color=CYAN
):

    card = ctk.CTkFrame(

        parent,

        fg_color="#03070C",

        corner_radius=35,

        border_width=1,

        border_color=CYAN_DARK,

        height=70
    )

    card.grid_propagate(False)


    ctk.CTkLabel(

        card,

        text=title,

        font=("Consolas", 8, "bold"),

        text_color=CYAN

    ).pack(
        pady=(6, 0)
    )


    value_label = ctk.CTkLabel(

        card,

        text=value,

        font=("Consolas", 19, "bold"),

        text_color=value_color
    )

    value_label.pack(
        pady=(0, 0)
    )


    ctk.CTkLabel(

        card,

        text=title,

        font=("Consolas", 7, "bold"),

        text_color=value_color

    ).pack(
        pady=(0, 3)
    )


    return card, value_label


# =========================================================
# CAMERA BOTTOM GAUGES
# =========================================================

ear_gauge, ear_gauge_value = create_gauge(

    gauge_frame,

    "EAR",

    "0.00",

    CYAN
)


drowsiness_gauge, drowsiness_gauge_value = create_gauge(

    gauge_frame,

    "DROWSINESS",

    "0%",

    GREEN
)


blink_gauge, blink_gauge_value = create_gauge(

    gauge_frame,

    "BLINK COUNT",

    "0",

    CYAN
)


ear_gauge.grid(
    row=0,
    column=0,
    sticky="ew",
    padx=4
)


drowsiness_gauge.grid(
    row=0,
    column=1,
    sticky="ew",
    padx=4
)


blink_gauge.grid(
    row=0,
    column=2,
    sticky="ew",
    padx=4
)

# Drowsiness value is displayed under camera.
# Keep this alias so existing detection code continues working.
drowsiness_display = drowsiness_gauge_value

# =========================================================
# RIGHT PANEL
# =========================================================

right_panel = ctk.CTkFrame(
    top,
    fg_color=PANEL,
    corner_radius=10,
    border_width=1,
    border_color=CYAN_DARK
)

right_panel.grid(
    row=0,
    column=2,
    sticky="nsew",
    padx=(6, 0),
    pady=0
)

# ---------------------------------------------------------
# RIGHT PANEL LAYOUT
# ---------------------------------------------------------

right_panel.grid_rowconfigure(
    0,
    weight=0
)

right_panel.grid_rowconfigure(
    1,
    weight=0
)

right_panel.grid_rowconfigure(
    2,
    weight=1
)

right_panel.grid_columnconfigure(
    0,
    weight=1
)


# =========================================================
# LIVE ANALYTICS TITLE
# =========================================================

ctk.CTkLabel(
    right_panel,
    text="LIVE ANALYTICS",
    font=("Arial", 15, "bold"),
    text_color=CYAN
).grid(
    row=0,
    column=0,
    pady=(10, 7)
)


# =========================================================
# ANALYTICS CONTAINER
# =========================================================

analytics_container = ctk.CTkFrame(
    right_panel,
    fg_color="transparent"
)

analytics_container.grid(
    row=1,
    column=0,
    sticky="ew",
    padx=10,
    pady=(0, 6)
)

analytics_container.grid_columnconfigure(
    0,
    weight=1
)


# =========================================================
# ANALYTICS CARD
# =========================================================

def create_analytics_card(
    parent,
    title,
    value,
    value_color=CYAN,
    icon="●"
):

    card = ctk.CTkFrame(
        parent,
        fg_color="#07131D",
        corner_radius=8,
        border_width=1,
        border_color="#0C2836",
        height=52
    )

    card.pack(
        fill="x",
        pady=3
    )

    card.pack_propagate(False)


    # ICON

    icon_label = ctk.CTkLabel(
        card,
        text=icon,
        font=("Arial", 15, "bold"),
        text_color=CYAN
    )

    icon_label.pack(
        side="left",
        padx=(10, 7)
    )


    # TEXT AREA

    text_frame = ctk.CTkFrame(
        card,
        fg_color="transparent"
    )

    text_frame.pack(
        side="left",
        fill="both",
        expand=True
    )


    ctk.CTkLabel(
        text_frame,
        text=title,
        font=("Arial", 8, "bold"),
        text_color=GREY
    ).pack(
        anchor="w",
        pady=(5, 0)
    )


    value_label = ctk.CTkLabel(
        text_frame,
        text=value,
        font=("Consolas", 11, "bold"),
        text_color=value_color
    )

    value_label.pack(
        anchor="w",
        pady=(0, 4)
    )


    return value_label


# =========================================================
# SESSION TIME
# =========================================================

session_time_value = create_analytics_card(
    analytics_container,
    "SESSION TIME",
    "00:00:00",
    CYAN,
    "◷"
)


# =========================================================
# FACE STATUS
# =========================================================

confidence_value = create_analytics_card(
    analytics_container,
    "FACE STATUS",
    "--",
    GREEN,
    "◎"
)


# =========================================================
# FPS
# =========================================================

fps_value = create_analytics_card(
    analytics_container,
    "FPS",
    "--",
    GREEN,
    "◌"
)


# =========================================================
# YAWN COUNT
# =========================================================

yawn_value = create_analytics_card(
    analytics_container,
    "YAWN COUNT",
    "0",
    WHITE,
    "◉"
)


# =========================================================
# EAR TREND SECTION
# =========================================================

graph_section = ctk.CTkFrame(
    right_panel,
    fg_color="transparent"
)

graph_section.grid(
    row=2,
    column=0,
    sticky="nsew",
    padx=10,
    pady=(0, 10)
)

graph_section.grid_rowconfigure(
    1,
    weight=1
)

graph_section.grid_columnconfigure(
    0,
    weight=1
)


# =========================================================
# EAR GRAPH TITLE
# =========================================================

ctk.CTkLabel(
    graph_section,
    text="EAR TREND",
    font=("Arial", 10, "bold"),
    text_color=CYAN
).grid(
    row=0,
    column=0,
    sticky="w",
    pady=(3, 5)
)


# =========================================================
# GRAPH
# =========================================================

graph_canvas = tk.Canvas(
    graph_section,
    height=120,
    bg="#020509",
    highlightthickness=1,
    highlightbackground=CYAN_DARK
)

graph_canvas.grid(
    row=1,
    column=0,
    sticky="nsew"
)

# =========================================================
# EAR GRAPH
# =========================================================

def update_ear_graph(current_ear):

    if current_ear > 0:
        ear_history.append(current_ear)
    else:
        ear_history.append(None)


    if len(ear_history) > 60:
        ear_history.pop(0)


    graph_canvas.delete("all")


    graph_width = max(
        graph_canvas.winfo_width(),
        200
    )


    graph_height = max(
        graph_canvas.winfo_height(),
        50
    )


    # GRID

    for y in (12, 25, 38):
        graph_canvas.create_line(
            0,
            y,
            graph_width,
            y,
            fill="#10202B"
        )


    # THRESHOLD

    threshold_y = (

        graph_height
        -
        (EAR_THRESHOLD / 0.5)
        *
        graph_height
    )


    graph_canvas.create_line(

        0,
        threshold_y,
        graph_width,
        threshold_y,

        fill=RED,

        dash=(5, 3)
    )


    # POINTS

    points = []


    n = max(
        len(ear_history) - 1,
        1
    )


    for i, value in enumerate(ear_history):

        if value is None:
            continue


        x = (

            i / n
        ) * (

            graph_width - 10
        ) + 5


        value = max(
            0.0,
            min(value, 0.5)
        )


        y = (

            graph_height
            -
            (value / 0.5)
            *
            graph_height
        )


        points.append(
            (x, y)
        )


    if len(points) >= 2:

        for p1, p2 in zip(
            points,
            points[1:]
        ):

            graph_canvas.create_line(

                p1[0],
                p1[1],
                p2[0],
                p2[1],

                fill=CYAN,

                width=2
            )


    if points:

        x, y = points[-1]

        graph_canvas.create_oval(

            x - 3,
            y - 3,
            x + 3,
            y + 3,

            fill=GREEN,

            outline=""
        )


# =========================================================
# BUTTON FUNCTIONS
# =========================================================

def start_monitoring():

    global monitoring
    global start_time
    global alarm_on
    global counter
    global drowsiness_score
    global closed_frame_count
    global blink_candidate
    global blink_count

    global yawn_count
    global yawn_frames
    global previous_yawning


    monitoring = True

    start_time = time.time()

    counter = 0

    blink_count = 0

    drowsiness_score = 0

    alarm_on = False

    closed_frame_count = 0

    blink_candidate = False

    yawn_count = 0

    yawn_frames = 0

    previous_yawning = False


    # Reset camera bottom gauges

    ear_gauge_value.configure(
        text="0.00"
    )

    drowsiness_gauge_value.configure(
        text="0%",
        text_color=GREEN
    )

    blink_gauge_value.configure(
        text="0"
    )


    yawn_value.configure(
        text="0",
        text_color=WHITE
    )


    if alarm_ready:

        pygame.mixer.music.stop()


    camera_status.configure(

        text="● CAMERA ACTIVE",

        text_color=GREEN
    )


    alarm_status.configure(

        text="● OFF",

        text_color=GREY
    )


    alert_text.configure(

        text="SYSTEM SAFE",

        text_color=GREEN
    )


    alert_box.configure(

        fg_color="#071C17",

        border_color=GREEN
    )


    bottom_text.configure(

        text="JARVIS AI  |  MONITORING ACTIVE",

        text_color=GREEN
    )


    add_log(
        "Monitoring Started"
    )


# =========================================================
# STOP MONITORING
# =========================================================

def stop_monitoring():

    global monitoring
    global alarm_on


    monitoring = False

    alarm_on = False


    if alarm_ready:

        pygame.mixer.music.stop()


    camera_status.configure(

        text="● MONITORING PAUSED",

        text_color=YELLOW
    )


    alarm_status.configure(

        text="● OFF",

        text_color=GREY
    )


    eyes_status.configure(

        text="● PAUSED",

        text_color=YELLOW
    )


    alert_text.configure(

        text="MONITORING PAUSED",

        text_color=YELLOW
    )


    alert_box.configure(

        fg_color="#191706",

        border_color=YELLOW
    )


    drowsiness_gauge_value.configure(

        text="PAUSED",

        text_color=YELLOW
    )


    bottom_text.configure(

        text="JARVIS AI  |  MONITORING PAUSED",

        text_color=YELLOW
    )


    add_log(
        "Monitoring Paused"
    )


# =========================================================
# START BUTTON
# =========================================================

start_button = ctk.CTkButton(

    control_frame,

    text="▶  START",

    height=30,

    fg_color="#063B4A",

    hover_color="#07566A",

    text_color=CYAN,

    font=("Arial", 10, "bold"),

    command=start_monitoring
)

start_button.pack(

    fill="x",

    pady=2
)


# =========================================================
# STOP BUTTON
# =========================================================

stop_button = ctk.CTkButton(

    control_frame,

    text="■  STOP",

    height=30,

    fg_color="#25070B",

    hover_color="#4A0B12",

    text_color=RED,

    font=("Arial", 10, "bold"),

    command=stop_monitoring
)

stop_button.pack(

    fill="x",

    pady=2
)


# =========================================================
# BOTTOM PANELS
# =========================================================

bottom_panels = ctk.CTkFrame(

    main_area,

    fg_color=BG,

    corner_radius=0
)

bottom_panels.grid(

    row=1,

    column=0,

    sticky="nsew"
)


bottom_panels.grid_columnconfigure(
    0,
    weight=1
)

bottom_panels.grid_columnconfigure(
    1,
    weight=1
)

bottom_panels.grid_rowconfigure(
    0,
    weight=1
)


# =========================================================
# SYSTEM LOG
# =========================================================

system_log_panel = ctk.CTkFrame(

    bottom_panels,

    fg_color=PANEL,

    corner_radius=9,

    border_width=1,

    border_color=CYAN_DARK
)

system_log_panel.grid(

    row=0,

    column=0,

    sticky="nsew",

    padx=(0, 4)
)


ctk.CTkLabel(

    system_log_panel,

    text="✦  SYSTEM LOG",

    font=("Consolas", 11, "bold"),

    text_color=CYAN

).pack(

    anchor="w",

    padx=12,

    pady=(6, 3)
)


log_text = tk.Text(

    system_log_panel,

    bg="#020509",

    fg=GREEN,

    insertbackground=CYAN,

    font=("Consolas", 8),

    relief="flat",

    bd=0,

    height=4
)

log_text.pack(

    fill="both",

    expand=True,

    padx=8,

    pady=(0, 6)
)

log_text.configure(

    state="disabled"
)


# =========================================================
# LOG FUNCTION
# =========================================================

def add_log(message):

    current_time = datetime.now().strftime(
        "%H:%M:%S"
    )


    log_text.configure(
        state="normal"
    )


    log_text.insert(

        "end",

        f"{current_time}  ✓  {message}\n"
    )


    log_text.see("end")


    log_text.configure(
        state="disabled"
    )


# INITIAL LOGS

add_log("System Initialized")
add_log("Camera Connected")
add_log("JARVIS AI Engine Online")


# =========================================================
# QUICK STATS
# =========================================================

quick_stats_panel = ctk.CTkFrame(

    bottom_panels,

    fg_color=PANEL,

    corner_radius=9,

    border_width=1,

    border_color=CYAN_DARK
)

quick_stats_panel.grid(

    row=0,

    column=1,

    sticky="nsew",

    padx=(4, 0)
)


ctk.CTkLabel(

    quick_stats_panel,

    text="♙  QUICK STATS",

    font=("Consolas", 11, "bold"),

    text_color=CYAN

).pack(

    anchor="w",

    padx=12,

    pady=(6, 3)
)


stats_container = ctk.CTkFrame(

    quick_stats_panel,

    fg_color="transparent"
)

stats_container.pack(

    fill="both",

    expand=True,

    padx=8,

    pady=(0, 6)
)


# =========================================================
# QUICK STAT
# =========================================================

def create_quick_stat(

    parent,
    title_text,
    value_text

):

    card = ctk.CTkFrame(

        parent,

        fg_color="#071019",

        corner_radius=7,

        border_width=1,

        border_color=CYAN_DARK
    )

    card.pack(

        side="left",

        fill="both",

        expand=True,

        padx=3
    )


    ctk.CTkLabel(

        card,

        text=title_text,

        font=("Arial", 7, "bold"),

        text_color=GREY

    ).pack(
        pady=(6, 1)
    )


    value = ctk.CTkLabel(

        card,

        text=value_text,

        font=("Consolas", 15, "bold"),

        text_color=CYAN
    )

    value.pack()


    return value


total_blinks_stat = create_quick_stat(
    stats_container,
    "TOTAL BLINKS",
    "0"
)


max_ear_stat = create_quick_stat(
    stats_container,
    "MAX EAR",
    "0.00"
)


alerts_stat = create_quick_stat(
    stats_container,
    "ALERTS TODAY",
    "0"
)


drive_time_stat = create_quick_stat(
    stats_container,
    "DRIVE TIME",
    "00:00"
)


# =========================================================
# FOOTER
# =========================================================

bottom = ctk.CTkFrame(

    app,

    height=32,

    fg_color="#050B12",

    corner_radius=7,

    border_width=1,

    border_color=CYAN_DARK
)

bottom.pack(

    fill="x",

    padx=10,

    pady=(3, 7)
)

bottom.pack_propagate(False)


bottom_text = ctk.CTkLabel(

    bottom,

    text="JARVIS AI  |  AI POWERED DRIVER MONITORING  |  SYSTEM READY",

    font=("Consolas", 9, "bold"),

    text_color=GREY
)

bottom_text.pack(

    side="left",

    padx=15
)


ctk.CTkLabel(

    bottom,

    text="B.Tech CSE (AI & ML)  |  NIET",

    font=("Arial", 9, "bold"),

    text_color=CYAN

).pack(

    side="right",

    padx=15
)


# =========================================================
# WEBCAM
# =========================================================

cap = cv2.VideoCapture(0)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    1280
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    720
)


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
# CAMERA UPDATE
# =========================================================

def update_camera():

    global counter
    global alarm_on
    global blink_count

    global closed_frame_count
    global blink_candidate

    global last_time
    global drowsiness_score
    global max_ear
    global alert_count

    global yawn_count
    global yawn_frames
    global previous_yawning


    # =====================================================
    # PAUSED
    # =====================================================

    if not monitoring:

        app.after(
            100,
            update_camera
        )

        return


    # =====================================================
    # READ FRAME
    # =====================================================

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


    # MIRROR

    frame = cv2.flip(
        frame,
        1
    )


    h, w, _ = frame.shape


    # =====================================================
    # MEDIAPIPE
    # =====================================================

    rgb = cv2.cvtColor(

        frame,

        cv2.COLOR_BGR2RGB
    )


    results = face_mesh.process(rgb)


    status = "NO FACE"

    status_color = CV_YELLOW

    ear = 0.0


    # =====================================================
    # FACE FOUND
    # =====================================================

    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]


        face_status.configure(

            text="● DETECTED",

            text_color=GREEN
        )


        # =================================================
        # MOUTH
        # =================================================

        mouth = []


        for idx in MOUTH:

            x = int(

                face_landmarks.landmark[idx].x
                *
                w
            )

            y = int(

                face_landmarks.landmark[idx].y
                *
                h
            )


            mouth.append(
                (x, y)
            )


            cv2.circle(

                frame,

                (x, y),

                2,

                CV_GREEN,

                -1
            )


        mar = mouth_aspect_ratio(mouth)


        # =================================================
        # YAWN
        # =================================================

        if mar > MAR_THRESHOLD:

            yawn_frames += 1

        else:

            yawn_frames = 0
            previous_yawning = False


        if yawn_frames >= YAWN_FRAMES:

            status = "YAWNING"

            status_color = CV_YELLOW


            if not previous_yawning:

                yawn_count += 1


                yawn_value.configure(

                    text=str(yawn_count),

                    text_color=YELLOW
                )


                add_log(
                    "Yawn Detected"
                )


                previous_yawning = True


        # =================================================
        # EYES
        # =================================================

        left_eye = []
        right_eye = []


        for idx in LEFT_EYE:

            x = int(

                face_landmarks.landmark[idx].x
                *
                w
            )

            y = int(

                face_landmarks.landmark[idx].y
                *
                h
            )


            left_eye.append(
                (x, y)
            )


            cv2.circle(

                frame,

                (x, y),

                2,

                CV_GREEN,

                -1
            )


        for idx in RIGHT_EYE:

            x = int(

                face_landmarks.landmark[idx].x
                *
                w
            )

            y = int(

                face_landmarks.landmark[idx].y
                *
                h
            )


            right_eye.append(
                (x, y)
            )


            cv2.circle(

                frame,

                (x, y),

                2,

                CV_GREEN,

                -1
            )


        # =================================================
        # EAR
        # =================================================

        leftEAR = eye_aspect_ratio(left_eye)

        rightEAR = eye_aspect_ratio(right_eye)


        ear = (
            leftEAR +
            rightEAR
        ) / 2.0


        max_ear = max(
            max_ear,
            ear
        )


        # =================================================
        # CAMERA BOTTOM EAR
        # =================================================

        max_ear_stat.configure(
            text=f"{max_ear:.2f}"
        )


        ear_gauge_value.configure(
            text=f"{ear:.2f}"
        )


        update_ear_graph(ear)


        # =================================================
        # FACE STATUS
        # =================================================

        confidence_value.configure(

            text="● TRACKING",

            text_color=GREEN
        )


        # =================================================
        # EYES CLOSED
        # =================================================

        if ear < EAR_THRESHOLD:

            counter += 1

            closed_frame_count += 1


            status = "EYES CLOSED"

            status_color = CV_RED


            eyes_status.configure(

                text="● CLOSED",

                text_color=RED
            )


            # BLINK CANDIDATE

            if closed_frame_count >= BLINK_MIN_FRAMES:

                blink_candidate = True


            # =================================================
            # DROWSINESS SCORE
            # =================================================

            eye_score = (

                (
                    EAR_THRESHOLD - ear
                )
                /
                EAR_THRESHOLD

            ) * 30


            eye_score = max(

                0,

                min(
                    30,
                    eye_score
                )
            )


            frame_score = min(

                (
                    counter
                    /
                    CLOSED_FRAMES
                ) * 70,

                70
            )


            drowsiness_score = int(

                min(

                    100,

                    eye_score +
                    frame_score
                )
            )


            # =================================================
            # RISK
            # =================================================

            if drowsiness_score < 30:

                risk_level = "LOW RISK"
                score_color = GREEN

            elif drowsiness_score < 60:

                risk_level = "MODERATE RISK"
                score_color = YELLOW

            else:

                risk_level = "HIGH RISK"
                score_color = RED


            # =================================================
            # CAMERA BOTTOM DROWSINESS
            # =================================================

            drowsiness_gauge_value.configure(

                text=f"{drowsiness_score}%",

                text_color=score_color
            )


            # =================================================
            # DROWSINESS ALERT
            # =================================================

            if counter >= CLOSED_FRAMES:

                status = "DROWSINESS DETECTED"

                status_color = CV_RED


                alarm_status.configure(

                    text="● ALARM ON",

                    text_color=RED
                )


                alert_box.configure(

                    fg_color=RED_DARK,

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


                if not alarm_on:

                    alarm_on = True

                    alert_count += 1


                    alerts_stat.configure(

                        text=str(alert_count),

                        text_color=RED
                    )


                    add_log(
                        "DROWSINESS ALERT TRIGGERED"
                    )


                    if alarm_ready:

                        pygame.mixer.music.play(
                            loops=-1
                        )


        # =================================================
        # EYES OPEN
        # =================================================

        else:

            # BLINK

            if blink_candidate:

                if closed_frame_count < CLOSED_FRAMES:

                    blink_count += 1


                    # CAMERA BOTTOM BLINK COUNT

                    blink_gauge_value.configure(

                        text=str(blink_count)
                    )


                    total_blinks_stat.configure(

                        text=str(blink_count)
                    )


                    add_log(
                        "Blink Detected"
                    )


            # RESET

            counter = 0

            closed_frame_count = 0

            blink_candidate = False

            drowsiness_score = 0


            drowsiness_gauge_value.configure(

                text="0%",

                text_color=GREEN
            )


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


            # STOP ALARM

            if alarm_on:

                alarm_on = False


                if alarm_ready:

                    pygame.mixer.music.stop()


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

            text="● SEARCHING",

            text_color=YELLOW
        )


        counter = 0

        blink_candidate = False

        closed_frame_count = 0

        drowsiness_score = 0

        yawn_frames = 0

        previous_yawning = False


        drowsiness_gauge_value.configure(

            text="0%",

            text_color=GREEN
        )


        camera_status_label.configure(

            text="STATUS : FACE NOT DETECTED",

            text_color=YELLOW
        )


    # =====================================================
    # CAMERA TEXT
    # =====================================================

    cv2.putText(

        frame,

        status,

        (18, 35),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.75,

        status_color,

        2
    )


    # =====================================================
    # FPS
    # =====================================================

    current_time = time.time()


    fps = int(

        1 /
        max(

            current_time -
            last_time,

            0.001
        )
    )


    last_time = current_time


    fps_value.configure(
        text=str(fps)
    )


    # =====================================================
    # IMAGE
    # =====================================================

    frame_rgb = cv2.cvtColor(

        frame,

        cv2.COLOR_BGR2RGB
    )


    img = Image.fromarray(
        frame_rgb
    )


    # =====================================================
    # RESPONSIVE 16:9 CAMERA
    # =====================================================

    box_w = camera_area.winfo_width()

    box_h = camera_area.winfo_height()


    if box_w > 50 and box_h > 50:

        target_ratio = 16 / 9


        display_w = box_w - 8


        display_h = int(

            display_w /
            target_ratio
        )


        if display_h > box_h - 8:

            display_h = box_h - 8


            display_w = int(

                display_h *
                target_ratio
            )


        img = img.resize(

            (
                display_w,
                display_h
            ),

            Image.Resampling.LANCZOS
        )


        ctk_img = ctk.CTkImage(

            light_image=img,

            dark_image=img,

            size=(
                display_w,
                display_h
            )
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


    app.after(
        20,
        update_camera
    )


# =========================================================
# TIME
# =========================================================

def update_time():

    now = datetime.now()


    # HEADER CLOCK

    time_label.configure(

        text=now.strftime("%H:%M:%S")
    )


    # SESSION ELAPSED TIME

    elapsed = int(
        time.time() - start_time
    )


    hours = elapsed // 3600

    minutes = (
        elapsed % 3600
    ) // 60

    seconds = elapsed % 60


    session_time = (

        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


    # RIGHT PANEL SESSION TIME

    session_time_value.configure(

        text=session_time
    )


    # BOTTOM QUICK STATS

    drive_time_stat.configure(

        text=f"{minutes:02d}:{seconds:02d}"
    )


    app.after(
        1000,
        update_time
    )


# =========================================================
# CLOSE
# =========================================================

def close_app():

    global alarm_on

    alarm_on = False


    try:

        if alarm_ready:

            pygame.mixer.music.stop()

            pygame.mixer.quit()

    except Exception:

        pass


    try:

        cap.release()

    except Exception:

        pass


    try:

        face_mesh.close()

    except Exception:

        pass


    app.destroy()


# =========================================================
# WINDOW CLOSE
# =========================================================

app.protocol(

    "WM_DELETE_WINDOW",

    close_app
)


# =========================================================
# START APPLICATION
# =========================================================

update_time()

update_camera()

app.mainloop()