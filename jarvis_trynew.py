import os
import time
from datetime import datetime

import cv2
import mediapipe as mp
import customtkinter as ctk
import tkinter as tk
from PIL import Image
from scipy.spatial import distance

# ============================================================
# JARVIS AI - DRIVER DROWSINESS & DISTRACTION DETECTION
# Cyberpunk dashboard UI
# ============================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ---------------- COLORS ----------------
BG = "#01060B"
PANEL = "#040D14"
PANEL2 = "#06131B"
CARD = "#061019"
CARD2 = "#071720"

CYAN = "#00D9FF"
CYAN_DARK = "#08758A"
CYAN_DIM = "#073747"
GREEN = "#00FF66"
GREEN_DARK = "#06351F"
RED = "#FF2148"
RED_DARK = "#3A0811"
YELLOW = "#FFD400"

WHITE = "#EAF7FF"
GREY = "#78909C"
GRID = "#102A35"
BLACK = "#000307"

# ---------------- DETECTION SETTINGS ----------------
EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 20
MAR_THRESHOLD = 0.60
YAWN_FRAMES = 8
BLINK_MIN_FRAMES = 2

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 13, 14, 78, 308]

# ---------------- STATE ----------------
blink_count = 0
yawn_count = 0
closed_frames = 0
blink_candidate = False
yawn_frames = 0
previous_yawning = False

alarm_on = False
monitoring = True

drowsiness_score = 0
max_ear = 0.0
alert_count = 0

ear_history = []
start_time = time.time()
last_frame_time = time.time()

# ============================================================
# HELPERS
# ============================================================

def eye_aspect_ratio(eye):
    a = distance.euclidean(eye[1], eye[5])
    b = distance.euclidean(eye[2], eye[4])
    c = distance.euclidean(eye[0], eye[3])
    return 0.0 if c == 0 else (a + b) / (2.0 * c)


def mouth_aspect_ratio(mouth):
    vertical = distance.euclidean(mouth[2], mouth[3])
    horizontal = distance.euclidean(mouth[0], mouth[1])
    return 0.0 if horizontal == 0 else vertical / horizontal


# ============================================================
# MEDIAPIPE
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ============================================================
# WINDOW
# ============================================================

app = ctk.CTk()
app.title("JARVIS AI - Driver Drowsiness Detection System")
app.geometry("1400x900")
app.minsize(1200, 760)
app.configure(fg_color=BG)

try:
    app.state("zoomed")
except Exception:
    pass


# ============================================================
# GENERIC UI
# ============================================================

def lbl(parent, text, size=12, color=WHITE, bold=False, font="Arial"):
    return ctk.CTkLabel(
        parent,
        text=text,
        font=(font, size, "bold" if bold else "normal"),
        text_color=color
    )


def panel(parent, border=CYAN_DARK, fg=PANEL, radius=8, width=None, height=None):
    kwargs = dict(
        master=parent,
        fg_color=fg,
        corner_radius=radius,
        border_width=1,
        border_color=border
    )
    if width is not None:
        kwargs["width"] = width
    if height is not None:
        kwargs["height"] = height
    return ctk.CTkFrame(**kwargs)


def title_bar(parent, text, icon="◆"):
    row = ctk.CTkFrame(parent, fg_color="transparent", height=28)
    row.pack(fill="x", padx=14, pady=(8, 4))
    row.pack_propagate(False)

    lbl(row, f"{icon}  {text}", 11, CYAN, True, "Consolas").pack(
        side="left"
    )

    # little futuristic separator
    c = tk.Canvas(
        row, bg=PANEL, highlightthickness=0, height=18, width=90
    )
    c.pack(side="right")
    c.create_line(0, 9, 75, 9, fill=CYAN_DARK, width=1)
    c.create_line(76, 9, 90, 9, fill=CYAN, width=1)


# ============================================================
# HEADER
# ============================================================

header = panel(app, CYAN_DARK, "#02080E", 7, height=72)
header.pack(fill="x", padx=10, pady=(8, 5))
header.pack_propagate(False)

# left brand
brand = ctk.CTkFrame(header, fg_color="transparent")
brand.pack(side="left", fill="y", padx=18)

reactor = tk.Canvas(
    brand, width=52, height=52, bg="#02080E", highlightthickness=0
)
reactor.pack(side="left", pady=9)

reactor.create_oval(6, 6, 46, 46, outline=CYAN, width=2)
reactor.create_oval(13, 13, 39, 39, outline=CYAN, width=2)
reactor.create_oval(20, 20, 32, 32, outline=CYAN, width=2)
reactor.create_oval(23, 23, 29, 29, fill=CYAN, outline="")
reactor.create_line(26, 0, 26, 8, fill=CYAN, width=2)
reactor.create_line(26, 44, 26, 52, fill=CYAN, width=2)
reactor.create_line(0, 26, 8, 26, fill=CYAN, width=2)
reactor.create_line(44, 26, 52, 26, fill=CYAN, width=2)

lbl(brand, "JARVIS AI", 30, CYAN, True).pack(side="left", padx=9)

# center heading
lbl(
    header,
    "DRIVER DROWSINESS DETECTION SYSTEM",
    14,
    WHITE,
    True,
    "Consolas"
).pack(side="left", padx=35)

# right header
header_right = ctk.CTkFrame(header, fg_color="transparent")
header_right.pack(side="right", fill="y", padx=18)

live_lbl = lbl(header_right, "● LIVE", 14, GREEN, True)
live_lbl.pack(side="right", pady=24)

clock_lbl = lbl(header_right, "00:00:00", 17, WHITE, True, "Consolas")
clock_lbl.pack(side="right", padx=25, pady=20)

date_lbl = lbl(header_right, "14 AUG 2026", 9, GREY, True, "Consolas")
date_lbl.pack(side="right", pady=28)


# ============================================================
# MAIN GRID
# ============================================================

main = ctk.CTkFrame(app, fg_color=BG, corner_radius=0)
main.pack(fill="both", expand=True, padx=10, pady=2)

main.grid_columnconfigure(0, weight=0, minsize=305)
main.grid_columnconfigure(1, weight=1, minsize=600)
main.grid_columnconfigure(2, weight=0, minsize=330)

main.grid_rowconfigure(0, weight=1)
main.grid_rowconfigure(1, weight=0, minsize=178)


# ============================================================
# LEFT MAIN PANEL
# ============================================================

left = panel(main, CYAN_DARK, PANEL, 9)
left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

lbl(left, "SYSTEM STATUS", 15, CYAN, True).pack(pady=(12, 10))


def status_card(parent, title, value, color=GREEN, icon="●"):
    card = panel(parent, CYAN_DARK, CARD, 7, height=67)
    card.pack(fill="x", padx=16, pady=5)
    card.pack_propagate(False)

    icon_lbl = lbl(card, icon, 23, color, True)
    icon_lbl.place(x=16, rely=0.5, anchor="w")

    lbl(card, title, 9, GREY, True).place(x=66, y=16)
    value_lbl = lbl(card, f"●  {value}", 12, color, True)
    value_lbl.place(x=66, y=41)

    return card, value_lbl


camera_card, camera_value = status_card(
    left, "CAMERA", "CAMERA ACTIVE", GREEN, "◉"
)
face_card, face_value = status_card(
    left, "FACE", "DETECTED", GREEN, "◎"
)
eyes_card, eyes_value = status_card(
    left, "EYES", "OPEN", GREEN, "◌"
)
alarm_card, alarm_value = status_card(
    left, "ALARM", "OFF", GREY, "♧"
)

safe_box = panel(left, GREEN, GREEN_DARK, 7, height=57)
safe_box.pack(fill="x", padx=16, pady=(10, 6))
safe_box.pack_propagate(False)

safe_text = lbl(safe_box, "✦  SYSTEM SAFE", 15, GREEN, True)
safe_text.pack(expand=True)

lbl(left, "MONITORING CONTROLS", 10, CYAN, True).pack(pady=(10, 5))

controls = ctk.CTkFrame(left, fg_color="transparent")
controls.pack(fill="x", padx=16)

start_btn = ctk.CTkButton(
    controls,
    text="▶  START",
    height=43,
    fg_color="#063C4D",
    hover_color="#07586C",
    border_width=1,
    border_color=CYAN,
    text_color=CYAN,
    font=("Consolas", 11, "bold")
)
start_btn.pack(fill="x", pady=4)

stop_btn = ctk.CTkButton(
    controls,
    text="■  STOP",
    height=43,
    fg_color="#32070D",
    hover_color="#520A14",
    border_width=1,
    border_color=RED,
    text_color=RED,
    font=("Consolas", 11, "bold")
)
stop_btn.pack(fill="x", pady=4)


# ============================================================
# DRIVER INFO - LEFT BOTTOM
# ============================================================

driver_info = panel(left, CYAN_DARK, "#030B12", 7)
driver_info.pack(fill="x", padx=16, pady=(12, 8))

title_bar(driver_info, "DRIVER INFO", "◇")


def info_row(parent, name, value, color=WHITE):
    row = ctk.CTkFrame(parent, fg_color="transparent", height=25)
    row.pack(fill="x", padx=12)
    row.pack_propagate(False)

    lbl(row, name, 8, GREY, True).pack(side="left")
    lbl(row, value, 9, color, True, "Consolas").pack(side="right")


info_row(driver_info, "ID", "DRIVER_01")
info_row(driver_info, "STATUS", "ACTIVE", GREEN)
info_row(driver_info, "MODE", "REAL TIME", CYAN)
info_row(driver_info, "AI ENGINE", "JARVIS V2.1", WHITE)


# ============================================================
# CENTER PANEL
# ============================================================

center = panel(main, CYAN_DARK, PANEL, 9)
center.grid(row=0, column=1, sticky="nsew", padx=3)

center.grid_rowconfigure(1, weight=1)
center.grid_columnconfigure(0, weight=1)

lbl(center, "⌁  LIVE CAMERA FEED", 15, CYAN, True).grid(
    row=0, column=0, pady=(11, 7)
)

camera_outer = ctk.CTkFrame(
    center,
    fg_color=BLACK,
    corner_radius=9,
    border_width=2,
    border_color=CYAN
)
camera_outer.grid(
    row=1, column=0, sticky="nsew", padx=16, pady=(0, 7)
)

camera_label = ctk.CTkLabel(
    camera_outer,
    text="INITIALIZING CAMERA...",
    font=("Consolas", 15, "bold"),
    text_color=CYAN
)
camera_label.place(relx=0.5, rely=0.5, anchor="center")

center_status = lbl(
    center, "✓  STATUS : EYES OPEN  ✓", 18, GREEN, True, "Consolas"
)
center_status.grid(row=2, column=0, pady=(1, 8))

gauges = ctk.CTkFrame(center, fg_color="transparent")
gauges.grid(row=3, column=0, sticky="ew", padx=15, pady=(0, 12))

for i in range(3):
    gauges.grid_columnconfigure(i, weight=1)


def make_gauge(parent, title, initial, color):
    box = ctk.CTkFrame(
        parent,
        fg_color=BLACK,
        corner_radius=0,
        border_width=0
    )

    canvas = tk.Canvas(
        box,
        width=145,
        height=122,
        bg=BLACK,
        highlightthickness=0
    )
    canvas.pack(expand=True)

    # outer rings
    canvas.create_oval(
        18, 5, 127, 114,
        outline="#073747", width=2
    )
    canvas.create_oval(
        25, 12, 120, 107,
        outline="#0B2A37", width=1
    )

    # glowing arc
    canvas.create_arc(
        18, 5, 127, 114,
        start=215,
        extent=110,
        outline=color,
        width=4
    )

    # tick marks
    for angle in range(215, 326, 10):
        import math
        rad = math.radians(angle)
        x1 = 72.5 + 45 * math.cos(rad)
        y1 = 59.5 - 45 * math.sin(rad)
        x2 = 72.5 + 51 * math.cos(rad)
        y2 = 59.5 - 51 * math.sin(rad)
        canvas.create_line(x1, y1, x2, y2, fill=CYAN_DARK)

    canvas.create_text(
        72, 32, text=title,
        fill=CYAN,
        font=("Consolas", 8, "bold")
    )

    value_id = canvas.create_text(
        72, 61, text=initial,
        fill=color,
        font=("Consolas", 20, "bold")
    )

    canvas.create_text(
        72, 91, text=title,
        fill=color,
        font=("Consolas", 8, "bold")
    )

    return box, canvas, value_id


ear_box, ear_canvas, ear_value = make_gauge(
    gauges, "EAR", "0.28", CYAN
)
drow_box, drow_canvas, drow_value = make_gauge(
    gauges, "DROWSINESS", "0%", GREEN
)
blink_box, blink_canvas, blink_value = make_gauge(
    gauges, "BLINK COUNT", "0", CYAN
)

ear_box.grid(row=0, column=0, sticky="ew")
drow_box.grid(row=0, column=1, sticky="ew")
blink_box.grid(row=0, column=2, sticky="ew")


# ============================================================
# RIGHT ANALYTICS PANEL
# ============================================================

right = panel(main, CYAN_DARK, PANEL, 9)
right.grid(row=0, column=2, sticky="nsew", padx=(6, 0))

lbl(right, "LIVE ANALYTICS", 15, CYAN, True).pack(pady=(12, 8))

analytics = ctk.CTkFrame(right, fg_color="transparent")
analytics.pack(fill="x", padx=15)


def analytics_card(title, value, color=CYAN, icon="◉"):
    card = panel(analytics, CYAN_DARK, CARD, 7, height=62)
    card.pack(fill="x", pady=4)
    card.pack_propagate(False)

    lbl(card, icon, 20, color, True).pack(
        side="right", padx=15
    )

    textf = ctk.CTkFrame(card, fg_color="transparent")
    textf.pack(side="left", fill="both", expand=True, padx=13)

    lbl(textf, title, 8, GREY, True).pack(
        anchor="w", pady=(8, 0)
    )

    value_lbl = lbl(
        textf, value, 14, color, True, "Consolas"
    )
    value_lbl.pack(anchor="w", pady=(1, 5))

    return value_lbl


ear_analytics = analytics_card(
    "EAR VALUE", "0.28", CYAN, "⌁"
)

blink_analytics = analytics_card(
    "BLINK COUNT", "0", CYAN, "◉"
)

yawn_analytics = analytics_card(
    "YAWN COUNT", "0", YELLOW, "◌"
)

face_analytics = analytics_card(
    "FACE STATUS", "TRACKING", GREEN, "◎"
)

fps_analytics = analytics_card(
    "FPS", "0", CYAN, "▥"
)

session_value = analytics_card(
    "SESSION TIME", "00:00:00", CYAN, "◷"
)

dscore_value = analytics_card(
    "DROWSINESS SCORE", "0%", GREEN, "♧"
)

lbl(right, "EAR TREND", 10, CYAN, True).pack(
    anchor="w", padx=15, pady=(8, 5)
)

graph = tk.Canvas(
    right,
    height=145,
    bg="#010509",
    highlightthickness=1,
    highlightbackground=CYAN_DARK
)
graph.pack(fill="x", padx=15, pady=(0, 10))


def update_graph(value):
    ear_history.append(value if value > 0 else None)

    if len(ear_history) > 70:
        ear_history.pop(0)

    graph.delete("all")

    w = max(graph.winfo_width(), 250)
    h = max(graph.winfo_height(), 100)

    # grid
    for frac in (0.2, 0.4, 0.6, 0.8):
        y = int(h * frac)
        graph.create_line(
            0, y, w, y,
            fill=GRID
        )

    for frac in (0.2, 0.4, 0.6, 0.8):
        x = int(w * frac)
        graph.create_line(
            x, 0, x, h,
            fill="#0A2029"
        )

    # y labels
    graph.create_text(
        5, 10, text="0.50",
        anchor="w",
        fill=GREY,
        font=("Consolas", 7)
    )
    graph.create_text(
        5, h // 2, text="0.25",
        anchor="w",
        fill=GREY,
        font=("Consolas", 7)
    )
    graph.create_text(
        5, h - 5, text="0.00",
        anchor="w",
        fill=GREY,
        font=("Consolas", 7)
    )

    # threshold
    threshold_y = h - (EAR_THRESHOLD / 0.5) * h

    graph.create_line(
        0, threshold_y, w, threshold_y,
        fill=RED,
        dash=(7, 4),
        width=2
    )

    graph.create_text(
        55, threshold_y - 7,
        text="THRESHOLD",
        fill=RED,
        font=("Consolas", 7, "bold")
    )

    points = []
    n = max(len(ear_history) - 1, 1)

    for i, v in enumerate(ear_history):
        if v is None:
            continue

        v = max(0, min(v, 0.5))
        x = 5 + (i / n) * (w - 10)
        y = h - (v / 0.5) * h
        points.append((x, y))

    if len(points) >= 2:
        for a, b in zip(points, points[1:]):
            graph.create_line(
                a[0], a[1], b[0], b[1],
                fill=CYAN,
                width=2
            )

    if points:
        x, y = points[-1]
        graph.create_oval(
            x - 4, y - 4,
            x + 4, y + 4,
            fill=GREEN,
            outline=""
        )


# ============================================================
# BOTTOM AREA
# ============================================================

bottom = ctk.CTkFrame(main, fg_color=BG)
bottom.grid(
    row=1,
    column=0,
    columnspan=3,
    sticky="nsew",
    pady=(5, 0)
)

bottom.grid_columnconfigure(0, weight=1)
bottom.grid_columnconfigure(1, weight=1)

# ---------------- SYSTEM LOG ----------------

log_panel = panel(bottom, CYAN_DARK, PANEL, 8)
log_panel.grid(
    row=0,
    column=0,
    sticky="nsew",
    padx=(0, 5)
)

title_bar(log_panel, "SYSTEM LOG", "✦")

log_text = tk.Text(
    log_panel,
    bg="#010509",
    fg=GREEN,
    insertbackground=CYAN,
    font=("Consolas", 9),
    relief="flat",
    bd=0,
    height=6
)
log_text.pack(
    fill="both",
    expand=True,
    padx=10,
    pady=(0, 8)
)
log_text.configure(state="disabled")


def add_log(message):
    now = datetime.now().strftime("%H:%M:%S")

    log_text.configure(state="normal")
    log_text.insert(
        "end",
        f"{now}   ✓  {message}\n"
    )
    log_text.see("end")
    log_text.configure(state="disabled")


# ---------------- QUICK STATS ----------------

stats_panel = panel(bottom, CYAN_DARK, PANEL, 8)
stats_panel.grid(
    row=0,
    column=1,
    sticky="nsew",
    padx=(5, 0)
)

title_bar(stats_panel, "QUICK STATS", "♙")

stats = ctk.CTkFrame(
    stats_panel,
    fg_color="transparent"
)
stats.pack(
    fill="both",
    expand=True,
    padx=10,
    pady=(0, 8)
)

for i in range(4):
    stats.grid_columnconfigure(i, weight=1)


def stat_card(parent, title, value, color=CYAN, icon="◉"):
    card = panel(
        parent,
        CYAN_DARK,
        CARD,
        6
    )

    card.pack(
        side="left",
        fill="both",
        expand=True,
        padx=4
    )

    lbl(card, icon, 19, color, True).pack(
        pady=(9, 2)
    )

    lbl(card, title, 7, GREY, True).pack()

    value_lbl = lbl(
        card,
        value,
        17,
        color,
        True,
        "Consolas"
    )
    value_lbl.pack(pady=(2, 7))

    return value_lbl


total_blinks_stat = stat_card(
    stats, "TOTAL BLINKS", "0", CYAN, "◉"
)

max_ear_stat = stat_card(
    stats, "MAX EAR", "0.00", CYAN, "⌁"
)

alerts_stat = stat_card(
    stats, "ALERTS TODAY", "0", RED, "⚠"
)

drive_time_stat = stat_card(
    stats, "DRIVE TIME", "00:00", CYAN, "◷"
)


# ============================================================
# FOOTER
# ============================================================

footer = panel(
    app,
    CYAN_DARK,
    "#02080E",
    5,
    height=34
)
footer.pack(
    fill="x",
    padx=10,
    pady=(4, 7)
)
footer.pack_propagate(False)

lbl(
    footer,
    "AI POWERED DRIVER MONITORING",
    9,
    GREY,
    True,
    "Consolas"
).pack(side="left", padx=15, pady=7)

lbl(
    footer,
    "STAY ALERT, STAY SAFE.",
    9,
    GREY,
    True,
    "Consolas"
).pack(side="left", expand=True)

lbl(
    footer,
    "JARVIS AI SYSTEMS  ◉",
    9,
    CYAN,
    True,
    "Consolas"
).pack(side="right", padx=15)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if cap.isOpened():
    camera_value.configure(
        text="●  CAMERA ACTIVE",
        text_color=GREEN
    )
else:
    camera_value.configure(
        text="●  CAMERA OFFLINE",
        text_color=RED
    )


# ============================================================
# MONITORING CONTROLS
# ============================================================

def start_monitoring():
    global monitoring
    global start_time
    global closed_frames
    global blink_count
    global yawn_count
    global drowsiness_score
    global alarm_on
    global blink_candidate
    global yawn_frames
    global previous_yawning
    global alert_count
    global max_ear
    global ear_history

    monitoring = True
    start_time = time.time()

    closed_frames = 0
    blink_count = 0
    yawn_count = 0
    drowsiness_score = 0
    alarm_on = False
    blink_candidate = False
    yawn_frames = 0
    previous_yawning = False
    alert_count = 0
    max_ear = 0.0
    ear_history = []

    safe_box.configure(
        fg_color=GREEN_DARK,
        border_color=GREEN
    )
    safe_text.configure(
        text="✦  SYSTEM SAFE",
        text_color=GREEN
    )

    eyes_card.configure(border_color=CYAN_DARK)
    alarm_card.configure(border_color=CYAN_DARK)

    total_blinks_stat.configure(text="0")
    max_ear_stat.configure(text="0.00")
    alerts_stat.configure(text="0")
    drive_time_stat.configure(text="00:00")

    add_log("Monitoring Started")


def stop_monitoring():
    global monitoring
    global alarm_on

    monitoring = False
    alarm_on = False

    safe_box.configure(
        fg_color="#211A05",
        border_color=YELLOW
    )
    safe_text.configure(
        text="◈  MONITORING PAUSED",
        text_color=YELLOW
    )

    add_log("Monitoring Paused")


start_btn.configure(command=start_monitoring)
stop_btn.configure(command=stop_monitoring)


# ============================================================
# CAMERA HUD
# ============================================================

def draw_camera_overlay(frame, face_box=None, status="TRACKING"):
    h, w = frame.shape[:2]

    cyan_bgr = (255, 217, 0)
    green_bgr = (70, 255, 0)
    red_bgr = (40, 30, 255)

    if status in ("DROWSY", "DROWSINESS ALERT"):
        status_color = red_bgr
    elif status == "SEARCHING":
        status_color = (0, 220, 255)
    else:
        status_color = green_bgr

    # corner brackets
    L = 30
    p = 12

    corners = [
        (p, p, p + L, p),
        (p, p, p, p + L),

        (w - p, p, w - p - L, p),
        (w - p, p, w - p, p + L),

        (p, h - p, p + L, h - p),
        (p, h - p, p, h - p - L),

        (w - p, h - p, w - p - L, h - p),
        (w - p, h - p, w - p, h - p - L)
    ]

    for x1, y1, x2, y2 in corners:
        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            cyan_bgr,
            2
        )

    cv2.putText(
        frame,
        "● " + status,
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA
    )

    if face_box:
        x1, y1, x2, y2 = [
            int(v) for v in face_box
        ]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            cyan_bgr,
            1
        )

        q = 22

        accents = [
            (x1, y1, x1 + q, y1),
            (x1, y1, x1, y1 + q),

            (x2, y1, x2 - q, y1),
            (x2, y1, x2, y1 + q),

            (x1, y2, x1 + q, y2),
            (x1, y2, x1, y2 - q),

            (x2, y2, x2 - q, y2),
            (x2, y2, x2, y2 - q)
        ]

        for xa, ya, xb, yb in accents:
            cv2.line(
                frame,
                (xa, ya),
                (xb, yb),
                cyan_bgr,
                2
            )


# ============================================================
# CAMERA UPDATE
# ============================================================

def update_camera():
    global closed_frames
    global blink_count
    global blink_candidate
    global yawn_frames
    global previous_yawning
    global alarm_on
    global drowsiness_score
    global max_ear
    global alert_count
    global yawn_count
    global last_frame_time

    if not monitoring:
        app.after(80, update_camera)
        return

    ret, frame = cap.read()

    if not ret:
        camera_value.configure(
            text="●  CAMERA ERROR",
            text_color=RED
        )
        app.after(100, update_camera)
        return

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb)

    status = "SEARCHING"
    ear = 0.0
    face_box = None

    if results.multi_face_landmarks:

        lm = results.multi_face_landmarks[0].landmark

        status = "TRACKING"

        # ---------------- FACE BOX ----------------
        xs = [
            int(p.x * w)
            for p in lm
        ]

        ys = [
            int(p.y * h)
            for p in lm
        ]

        x1 = max(0, min(xs))
        x2 = min(w, max(xs))
        y1 = max(0, min(ys))
        y2 = min(h, max(ys))

        px = int((x2 - x1) * 0.08)
        py = int((y2 - y1) * 0.10)

        face_box = (
            max(0, x1 - px),
            max(0, y1 - py),
            min(w, x2 + px),
            min(h, y2 + py)
        )

        # ---------------- MOUTH / YAWN ----------------
        mouth = [
            (int(lm[i].x * w), int(lm[i].y * h))
            for i in MOUTH
        ]

        mar = mouth_aspect_ratio(mouth)

        if mar > MAR_THRESHOLD:
            yawn_frames += 1
        else:
            yawn_frames = 0
            previous_yawning = False

        if yawn_frames >= YAWN_FRAMES:
            if not previous_yawning:
                yawn_count += 1
                yawn_analytics.configure(
                    text=str(yawn_count),
                    text_color=YELLOW
                )
                add_log("Yawn Detected")
                previous_yawning = True

        # ---------------- EYES / EAR ----------------
        left_eye = [
            (int(lm[i].x * w), int(lm[i].y * h))
            for i in LEFT_EYE
        ]

        right_eye = [
            (int(lm[i].x * w), int(lm[i].y * h))
            for i in RIGHT_EYE
        ]

        ear = (
            eye_aspect_ratio(left_eye)
            + eye_aspect_ratio(right_eye)
        ) / 2.0

        max_ear = max(max_ear, ear)

        # FPS
        now = time.time()
        fps_now = int(
            1 / max(now - last_frame_time, 0.001)
        )
        last_frame_time = now

        fps_analytics.configure(
            text=str(min(fps_now, 60))
        )

        face_value.configure(
            text="●  DETECTED",
            text_color=GREEN
        )

        face_analytics.configure(
            text="TRACKING",
            text_color=GREEN
        )

        # ---------------- DROWSINESS ----------------
        if ear < EAR_THRESHOLD:

            closed_frames += 1

            eyes_card.configure(
                border_color=RED
            )

            eyes_value.configure(
                text="●  CLOSED",
                text_color=RED
            )

            if closed_frames >= BLINK_MIN_FRAMES:
                blink_candidate = True

            eye_score = (
                (EAR_THRESHOLD - ear)
                / EAR_THRESHOLD
            ) * 30

            eye_score = max(
                0,
                min(30, eye_score)
            )

            frame_score = min(
                (closed_frames / CLOSED_FRAMES) * 70,
                70
            )

            drowsiness_score = int(
                min(100, eye_score + frame_score)
            )

            if drowsiness_score < 30:
                score_color = GREEN
            elif drowsiness_score < 60:
                score_color = YELLOW
            else:
                score_color = RED

            center_status.configure(
                text="⚠  STATUS : EYES CLOSED",
                text_color=RED
            )

            safe_box.configure(
                fg_color="#211A05",
                border_color=YELLOW
            )

            safe_text.configure(
                text="◈  DROWSINESS MONITORING",
                text_color=YELLOW
            )

            if closed_frames >= CLOSED_FRAMES:

                status = "DROWSINESS ALERT"

                alarm_card.configure(
                    border_color=RED
                )

                alarm_value.configure(
                    text="●  ON",
                    text_color=RED
                )

                safe_box.configure(
                    fg_color=RED_DARK,
                    border_color=RED
                )

                safe_text.configure(
                    text="⚠  DROWSINESS ALERT",
                    text_color=RED
                )

                center_status.configure(
                    text="⚠  DROWSINESS DETECTED!",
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

        else:

            if (
                blink_candidate
                and closed_frames < CLOSED_FRAMES
            ):
                blink_count += 1

                total_blinks_stat.configure(
                    text=str(blink_count)
                )

                blink_analytics.configure(
                    text=str(blink_count)
                )

                add_log("Blink Detected")

            closed_frames = 0
            blink_candidate = False
            drowsiness_score = 0

            eyes_card.configure(
                border_color=CYAN_DARK
            )

            eyes_value.configure(
                text="●  OPEN",
                text_color=GREEN
            )

            center_status.configure(
                text="✓  STATUS : EYES OPEN  ✓",
                text_color=GREEN
            )

            safe_box.configure(
                fg_color=GREEN_DARK,
                border_color=GREEN
            )

            safe_text.configure(
                text="✦  SYSTEM SAFE",
                text_color=GREEN
            )

            alarm_card.configure(
                border_color=CYAN_DARK
            )

            alarm_value.configure(
                text="●  OFF",
                text_color=GREY
            )

            if alarm_on:
                alarm_on = False

        # ---------------- UPDATE UI ----------------
        ear_canvas.itemconfig(
            ear_value,
            text=f"{ear:.2f}"
        )

        drow_canvas.itemconfig(
            drow_value,
            text=f"{drowsiness_score}%",
            fill=(
                GREEN
                if drowsiness_score < 30
                else YELLOW
                if drowsiness_score < 60
                else RED
            )
        )

        blink_canvas.itemconfig(
            blink_value,
            text=str(blink_count)
        )

        ear_analytics.configure(
            text=f"{ear:.2f}"
        )

        dscore_value.configure(
            text=f"{drowsiness_score}%",
            text_color=(
                GREEN
                if drowsiness_score < 30
                else YELLOW
                if drowsiness_score < 60
                else RED
            )
        )

        max_ear_stat.configure(
            text=f"{max_ear:.2f}"
        )

        update_graph(ear)

    else:

        face_value.configure(
            text="●  SEARCHING",
            text_color=YELLOW
        )

        face_analytics.configure(
            text="SEARCHING",
            text_color=YELLOW
        )

        eyes_value.configure(
            text="●  --",
            text_color=GREY
        )

        center_status.configure(
            text="⌁  STATUS : FACE NOT DETECTED",
            text_color=YELLOW
        )

        safe_box.configure(
            fg_color="#211A05",
            border_color=YELLOW
        )

        safe_text.configure(
            text="◈  SEARCHING FOR DRIVER",
            text_color=YELLOW
        )

        drowsiness_score = 0

        drow_canvas.itemconfig(
            drow_value,
            text="0%",
            fill=GREEN
        )

        dscore_value.configure(
            text="0%",
            text_color=GREEN
        )

    # ---------------- DRAW CAMERA HUD ----------------
    draw_camera_overlay(
        frame,
        face_box,
        status
    )

    # ---------------- DISPLAY FRAME ----------------
    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    img = Image.fromarray(frame_rgb)

    box_w = max(
        camera_outer.winfo_width(),
        500
    )

    box_h = max(
        camera_outer.winfo_height(),
        280
    )

    ratio = 16 / 9

    dw = box_w - 8
    dh = int(dw / ratio)

    if dh > box_h - 8:
        dh = box_h - 8
        dw = int(dh * ratio)

    if dw > 20 and dh > 20:

        img = img.resize(
            (dw, dh),
            Image.Resampling.LANCZOS
        )

        cimg = ctk.CTkImage(
            light_image=img,
            dark_image=img,
            size=(dw, dh)
        )

        camera_label.configure(
            image=cimg,
            text=""
        )

        camera_label.image = cimg

    app.after(25, update_camera)


# ============================================================
# TIME
# ============================================================

def update_time():

    now = datetime.now()

    clock_lbl.configure(
        text=now.strftime("%H:%M:%S")
    )

    date_lbl.configure(
        text=now.strftime("%d %b %Y").upper()
    )

    elapsed = max(
        0,
        int(time.time() - start_time)
    )

    hh, rem = divmod(
        elapsed,
        3600
    )

    mm, ss = divmod(
        rem,
        60
    )

    session = (
        f"{hh:02d}:"
        f"{mm:02d}:"
        f"{ss:02d}"
    )

    session_value.configure(
        text=session
    )

    drive_time_stat.configure(
        text=f"{mm:02d}:{ss:02d}"
    )

    app.after(
        1000,
        update_time
    )


# ============================================================
# STARTUP LOG
# ============================================================

add_log("System Initialized")

if cap.isOpened():
    add_log("Camera Connected")
else:
    add_log("Camera Connection Failed")

add_log("JARVIS AI Engine Online")


# ============================================================
# CLOSE
# ============================================================

def close_app():

    try:
        cap.release()
    except Exception:
        pass

    try:
        face_mesh.close()
    except Exception:
        pass

    app.destroy()


app.protocol(
    "WM_DELETE_WINDOW",
    close_app
)

# ============================================================
# RUN
# ============================================================

update_time()
update_camera()

app.mainloop()