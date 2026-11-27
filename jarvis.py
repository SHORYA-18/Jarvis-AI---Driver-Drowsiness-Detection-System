import os, time, math
from datetime import datetime
import cv2
import mediapipe as mp
import customtkinter as ctk
import tkinter as tk
from PIL import Image
from scipy.spatial import distance

# ============================================================
# JARVIS AI — Driver Drowsiness Detection
# UI rebuilt around the supplied Image-2 layout.
# ============================================================

ctk.set_appearance_mode("dark")

BG = "#02070D"
PANEL = "#06111A"
PANEL2 = "#081722"
CARD = "#07131D"
CYAN = "#00D9FF"
CYAN2 = "#00A9C9"
GREEN = "#00FF75"
RED = "#FF2148"
YELLOW = "#FFD400"
WHITE = "#EAF7FF"
GREY = "#718997"
GRID = "#102A35"

EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 20
MAR_THRESHOLD = 0.60
YAWN_FRAMES = 8
BLINK_MIN_FRAMES = 2

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 13, 14, 78, 308]

blink_count = 0
yawn_count = 0
closed_frames = 0
blink_candidate = False
yawn_frames = 0
previous_yawning = False
alert_count = 0
alarm_on = False
monitoring = True
max_ear = 0.0
drowsiness_score = 0
ear_history = []
start_time = time.time()
last_frame_time = time.time()

# ----------------------- helpers ----------------------------
def ear_value(points):
    a = distance.euclidean(points[1], points[5])
    b = distance.euclidean(points[2], points[4])
    c = distance.euclidean(points[0], points[3])
    return 0.0 if c == 0 else (a + b) / (2.0 * c)

def mar_value(points):
    h = distance.euclidean(points[0], points[1])
    return 0.0 if h == 0 else distance.euclidean(points[2], points[3]) / h

def elapsed_text():
    sec = int(time.time() - start_time)
    return f"{sec//3600:02d}:{(sec%3600)//60:02d}:{sec%60:02d}"

# ------------------------- app -------------------------------
app = ctk.CTk()
app.title("JARVIS AI - Driver Drowsiness Detection System")
app.geometry("1366x768")
app.minsize(1180, 680)
app.configure(fg_color=BG)
try:
    app.state("zoomed")
except Exception:
    pass

# Header
header = ctk.CTkFrame(app, fg_color="#030B12", border_color=CYAN2, border_width=1, corner_radius=5, height=64)
header.pack(fill="x", padx=9, pady=(7, 5))
header.pack_propagate(False)

brand = ctk.CTkFrame(header, fg_color="transparent", width=360)
brand.pack(side="left", fill="y")
brand.pack_propagate(False)
# reactor-style logo
logo = tk.Canvas(brand, width=58, height=54, bg="#030B12", highlightthickness=0)
logo.pack(side="left", padx=(10, 3))
logo.create_oval(13, 9, 49, 45, outline=CYAN, width=2)
logo.create_oval(22, 18, 40, 36, outline=CYAN, width=2)
logo.create_oval(29, 25, 33, 29, fill=CYAN, outline=CYAN)
logo.create_line(5,27,18,27, fill=CYAN, width=2)
logo.create_line(44,27,55,27, fill=CYAN, width=2)
logo.create_line(31,4,31,16, fill=CYAN, width=2)
logo.create_line(31,38,31,50, fill=CYAN, width=2)
ctk.CTkLabel(brand, text="JARVIS AI", font=("Arial", 29, "bold"), text_color=CYAN).pack(side="left")

ctk.CTkLabel(header, text="DRIVER DROWSINESS DETECTION SYSTEM", font=("Arial", 15, "bold"), text_color=WHITE).pack(side="left", padx=25)

live = ctk.CTkLabel(header, text="● LIVE", font=("Consolas", 13, "bold"), text_color=GREEN)
live.pack(side="right", padx=18)
clock = ctk.CTkLabel(header, text="00:00:00", font=("Consolas", 16, "bold"), text_color=WHITE)
clock.pack(side="right", padx=(10, 3))
date_label = ctk.CTkLabel(header, text="04 AUG 2026", font=("Consolas", 8, "bold"), text_color=GREY)
date_label.pack(side="right", padx=(0, 14))

# Main grid: deliberately fixed proportions matching Image 2.
root = ctk.CTkFrame(app, fg_color=BG)
root.pack(fill="both", expand=True, padx=9, pady=(0, 4))
root.grid_rowconfigure(0, weight=1, minsize=500)
root.grid_rowconfigure(1, weight=0, minsize=126)
root.grid_columnconfigure(0, weight=0, minsize=295)
root.grid_columnconfigure(1, weight=1, minsize=610)
root.grid_columnconfigure(2, weight=0, minsize=320)

# ----------------------- panel factory ----------------------
def panel(parent, **kw):
    return ctk.CTkFrame(parent, fg_color=PANEL, border_color=CYAN2, border_width=1, corner_radius=5, **kw)

def section_title(parent, text):
    return ctk.CTkLabel(parent, text=text, font=("Arial", 15, "bold"), text_color=CYAN)

# LEFT
left = panel(root)
left.grid(row=0, column=0, sticky="nsew", padx=(0,5))
left.grid_rowconfigure(7, weight=1)
section_title(left, "SYSTEM STATUS").pack(pady=(10,8))

def status_card(parent, title, value, color=GREEN, icon="●"):
    f = ctk.CTkFrame(parent, fg_color=CARD, border_color="#12303C", border_width=1, corner_radius=4, height=54)
    f.pack(fill="x", padx=14, pady=3)
    f.pack_propagate(False)
    ctk.CTkLabel(f, text=icon, font=("Arial", 15), text_color=color, width=28).pack(side="left", padx=(8,2))
    body = ctk.CTkFrame(f, fg_color="transparent")
    body.pack(side="left", fill="both", expand=True)
    ctk.CTkLabel(body, text=title, font=("Arial", 8), text_color=GREY).pack(anchor="w", pady=(7,0))
    val = ctk.CTkLabel(body, text=value, font=("Arial", 11, "bold"), text_color=color)
    val.pack(anchor="w")
    return val

camera_status = status_card(left, "CAMERA", "● CAMERA ACTIVE", GREEN, "▣")
face_status = status_card(left, "FACE", "● DETECTED", GREEN, "◉")
eye_status = status_card(left, "EYES", "● OPEN", GREEN, "◉")
alarm_status = status_card(left, "ALARM", "● OFF", GREY, "♧")

safe_box = ctk.CTkFrame(left, fg_color="#062018", border_color=GREEN, border_width=1, corner_radius=4, height=42)
safe_box.pack(fill="x", padx=16, pady=(8,5)); safe_box.pack_propagate(False)
safe_label = ctk.CTkLabel(safe_box, text="◇  SYSTEM SAFE", font=("Arial", 14, "bold"), text_color=GREEN)
safe_label.pack(expand=True)

ctk.CTkLabel(left, text="MONITORING CONTROLS", font=("Arial", 10, "bold"), text_color=CYAN).pack(pady=(6,2))
ctk.CTkFrame(left, height=1, fg_color=CYAN2).pack(fill="x", padx=18, pady=(0,4))
controls = ctk.CTkFrame(left, fg_color="transparent")
controls.pack(fill="x", padx=16)

def start_monitoring():
    global monitoring, start_time, closed_frames, blink_candidate, drowsiness_score, alarm_on
    monitoring = True; start_time = time.time(); closed_frames = 0; blink_candidate = False; drowsiness_score = 0; alarm_on = False
    add_log("Monitoring Started")

def stop_monitoring():
    global monitoring, alarm_on
    monitoring = False; alarm_on = False
    add_log("Monitoring Paused")

ctk.CTkButton(controls, text="▶  START", height=30, fg_color="#063D4E", hover_color="#09576A", text_color=CYAN, font=("Arial",10,"bold"), command=start_monitoring).pack(fill="x", pady=2)
ctk.CTkButton(controls, text="■  STOP", height=30, fg_color="#3B0710", hover_color="#590A15", text_color=RED, font=("Arial",10,"bold"), command=stop_monitoring).pack(fill="x", pady=2)

# Driver info is a distinct card in the left column, as in Image 2.
driver = ctk.CTkFrame(left, fg_color="#050D15", border_color=CYAN2, border_width=1, corner_radius=4)
driver.pack(fill="x", padx=10, pady=(8,7))
ctk.CTkLabel(driver, text="DRIVER INFO", font=("Consolas",11,"bold"), text_color=CYAN).pack(anchor="w", padx=10, pady=(7,3))
def drow(k,v,col=WHITE):
    r=ctk.CTkFrame(driver, fg_color="transparent", height=19); r.pack(fill="x", padx=10, pady=1)
    ctk.CTkLabel(r,text=k,font=("Arial",8),text_color=GREY).pack(side="left")
    ctk.CTkLabel(r,text=v,font=("Consolas",8,"bold"),text_color=col).pack(side="right")
drow("ID","DRIVER_01"); drow("STATUS","ACTIVE",GREEN); drow("MODE","REAL TIME",CYAN); drow("AI ENGINE","JARVIS V2.1")

# ----------------------- CENTER ------------------------------
center = panel(root)
center.grid(row=0,column=1,sticky="nsew",padx=3)
center.grid_rowconfigure(1, weight=1)
center.grid_columnconfigure(0, weight=1)
section_title(center, "⌁  LIVE CAMERA FEED").grid(row=0,column=0,pady=(9,5))

camera_box = ctk.CTkFrame(center, fg_color="#010508", border_color=CYAN, border_width=2, corner_radius=8)
camera_box.grid(row=1,column=0,sticky="nsew",padx=14,pady=(0,4))
camera_label = ctk.CTkLabel(camera_box,text="INITIALIZING CAMERA...",font=("Consolas",15,"bold"),text_color=CYAN)
camera_label.place(relx=.5,rely=.5,anchor="center")

status_line = ctk.CTkLabel(center,text="✓  STATUS : EYES OPEN  ✓",font=("Arial",18,"bold"),text_color=GREEN)
status_line.grid(row=2,column=0,pady=(3,6))

# Real canvas gauges: no overlap, no fake CTk rounded boxes.
gauge_row = ctk.CTkFrame(center,fg_color="transparent",height=115)
gauge_row.grid(row=3,column=0,sticky="ew",padx=30,pady=(0,8)); gauge_row.grid_propagate(False)
for i in range(3): gauge_row.grid_columnconfigure(i,weight=1)

def gauge(parent, title, initial, color):
    cv=tk.Canvas(parent,width=160,height=110,bg=BG,highlightthickness=0)
    cv.pack_propagate(False)
    def draw(value):
        cv.delete("all")
        w,h=160,110; cx,cy=80,54; r=39
        # faint outer ticks
        cv.create_oval(cx-r-5,cy-r-5,cx+r+5,cy+r+5,outline="#0A2530",width=1)
        cv.create_arc(cx-r,cy-r,cx+r,cy+r,start=220,extent=100,outline=CYAN2,width=2)
        cv.create_arc(cx-r,cy-r,cx+r,cy+r,start=220,extent=100,outline=color,width=4)
        # ticks
        for a in range(220,321,10):
            rad=math.radians(a); x1=cx+34*math.cos(rad); y1=cy-34*math.sin(rad); x2=cx+39*math.cos(rad); y2=cy-39*math.sin(rad)
            cv.create_line(x1,y1,x2,y2,fill=CYAN2,width=1)
        cv.create_text(cx,18,text=title,font=("Consolas",8,"bold"),fill=CYAN)
        cv.create_text(cx,53,text=value,font=("Consolas",20,"bold"),fill=color)
        cv.create_text(cx,88,text=title,font=("Consolas",8,"bold"),fill=color)
    draw(initial)
    return cv, draw

ear_cv, draw_ear = gauge(gauge_row,"EAR","0.00",CYAN)
drow_cv, draw_drow = gauge(gauge_row,"DROWSINESS","0%",GREEN)
blink_cv, draw_blink = gauge(gauge_row,"BLINK COUNT","0",CYAN)
ear_cv.grid(row=0,column=0); drow_cv.grid(row=0,column=1); blink_cv.grid(row=0,column=2)

# ------------------------ RIGHT ------------------------------
right = panel(root)
right.grid(row=0,column=2,sticky="nsew",padx=(5,0))
right.grid_rowconfigure(7,weight=1); right.grid_columnconfigure(0,weight=1)
section_title(right,"LIVE ANALYTICS").grid(row=0,column=0,pady=(9,7))

analytics = ctk.CTkFrame(right,fg_color="transparent")
analytics.grid(row=1,column=0,sticky="ew",padx=12)
analytics.grid_columnconfigure(0,weight=1)

def analytics_card(title,value,color=CYAN,icon="◌"):
    f=ctk.CTkFrame(analytics,fg_color=CARD,border_color="#12303C",border_width=1,corner_radius=4,height=52)
    f.pack(fill="x",pady=3); f.pack_propagate(False)
    ctk.CTkLabel(f,text=icon,font=("Arial",14,"bold"),text_color=color,width=30).pack(side="left",padx=(5,2))
    b=ctk.CTkFrame(f,fg_color="transparent"); b.pack(side="left",fill="both",expand=True)
    ctk.CTkLabel(b,text=title,font=("Arial",8,"bold"),text_color=GREY).pack(anchor="w",pady=(5,0))
    v=ctk.CTkLabel(b,text=value,font=("Consolas",11,"bold"),text_color=color); v.pack(anchor="w")
    return v

session_val=analytics_card("SESSION TIME","00:00:00",CYAN,"◷")
ear_val=analytics_card("EAR VALUE","0.00",CYAN,"⌁")
face_val=analytics_card("FACE STATUS","TRACKING",GREEN,"◎")
fps_val=analytics_card("FPS","0",CYAN,"▥")
yawn_val=analytics_card("BLINK / YAWN","0 / 0",WHITE,"◉")
drow_val=analytics_card("DROWSINESS SCORE","0%",GREEN,"♧")

# Graph
ctk.CTkLabel(right,text="EAR TREND",font=("Arial",10,"bold"),text_color=CYAN).grid(row=2,column=0,sticky="w",padx=14,pady=(4,2))
graph=tk.Canvas(right,bg="#020509",highlightthickness=1,highlightbackground="#0B2B37")
graph.grid(row=3,column=0,sticky="nsew",padx=14,pady=(0,10))
right.grid_rowconfigure(3,weight=1)

def draw_graph():
    graph.delete("all"); w=max(graph.winfo_width(),220); h=max(graph.winfo_height(),90)
    # grid
    for i in range(1,5): graph.create_line(0,i*h/5,w,i*h/5,fill=GRID)
    for i in range(1,7): graph.create_line(i*w/7,0,i*w/7,h,fill="#0A1C25")
    # labels
    graph.create_text(8,8,text="0.50",anchor="nw",fill=GREY,font=("Consolas",7))
    graph.create_text(8,h-18,text="0.00",anchor="nw",fill=GREY,font=("Consolas",7))
    threshold_y=h-(EAR_THRESHOLD/0.5)*h
    graph.create_line(0,threshold_y,w,threshold_y,fill=RED,dash=(7,4),width=1)
    graph.create_text(8,min(h-10,threshold_y+4),text="THRESHOLD",anchor="w",fill=RED,font=("Consolas",7,"bold"))
    vals=[v for v in ear_history if v is not None]
    if vals:
        vals=vals[-70:]; pts=[]
        for i,v in enumerate(vals):
            x=8+i*max(1,(w-16)/max(1,len(vals)-1)); y=h-5-(min(max(v,0),.5)/.5)*(h-10); pts.append((x,y))
        if len(pts)>1: graph.create_line(*[p for xy in pts for p in xy],fill=CYAN,width=2)
        x,y=pts[-1]; graph.create_oval(x-3,y-3,x+3,y+3,fill=GREEN,outline="")
    graph.after(100,draw_graph)

# ---------------- bottom row -------------------------------
bottom = ctk.CTkFrame(root,fg_color=BG)
bottom.grid(row=1,column=0,columnspan=3,sticky="nsew",pady=(1,0))
bottom.grid_columnconfigure(0,weight=3); bottom.grid_columnconfigure(1,weight=2); bottom.grid_rowconfigure(0,weight=1)

log_panel=panel(bottom); log_panel.grid(row=0,column=0,sticky="nsew",padx=(0,5))
ctk.CTkLabel(log_panel,text="✦  SYSTEM LOG",font=("Consolas",11,"bold"),text_color=CYAN).pack(anchor="w",padx=13,pady=(6,3))
log=tk.Text(log_panel,bg="#020509",fg=GREEN,font=("Consolas",8),relief="flat",bd=0,insertbackground=CYAN)
log.pack(fill="both",expand=True,padx=9,pady=(0,7)); log.configure(state="disabled")

def add_log(msg):
    log.configure(state="normal"); log.insert("end",f"{datetime.now().strftime('%H:%M:%S')}   ✓  {msg}\n"); log.see("end"); log.configure(state="disabled")
add_log("System Initialized"); add_log("Camera Connected"); add_log("JARVIS AI Engine Online")

stats_panel=panel(bottom); stats_panel.grid(row=0,column=1,sticky="nsew",padx=(5,0))
ctk.CTkLabel(stats_panel,text="♙  QUICK STATS",font=("Consolas",11,"bold"),text_color=CYAN).pack(anchor="w",padx=13,pady=(6,3))
stats=ctk.CTkFrame(stats_panel,fg_color="transparent"); stats.pack(fill="both",expand=True,padx=8,pady=(0,7))
for i in range(4): stats.grid_columnconfigure(i,weight=1)

def stat(title,value,color=CYAN):
    f=ctk.CTkFrame(stats,fg_color=CARD,border_color="#12303C",border_width=1,corner_radius=4)
    f.grid(row=0,column=len(stat.refs),sticky="nsew",padx=3)
    ctk.CTkLabel(f,text=title,font=("Arial",7,"bold"),text_color=GREY).pack(pady=(9,1))
    v=ctk.CTkLabel(f,text=value,font=("Consolas",15,"bold"),text_color=color); v.pack(); stat.refs.append(v); return v
stat.refs=[]
total_stat=stat("TOTAL BLINKS","0"); max_stat=stat("MAX EAR","0.00"); alert_stat=stat("ALERTS TODAY","0",RED); drive_stat=stat("DRIVE TIME","00:00")

# Footer
footer=ctk.CTkFrame(app,fg_color="#030B12",border_color=CYAN2,border_width=1,corner_radius=3,height=28)
footer.pack(fill="x",padx=9,pady=(3,7)); footer.pack_propagate(False)
ctk.CTkLabel(footer,text="AI POWERED DRIVER MONITORING",font=("Consolas",8),text_color=GREY).pack(side="left",padx=17)
ctk.CTkLabel(footer,text="STAY ALERT, STAY SAFE.",font=("Consolas",8),text_color=GREY).pack(side="left",expand=True)
ctk.CTkLabel(footer,text="JARVIS AI SYSTEMS",font=("Consolas",8,"bold"),text_color=CYAN).pack(side="right",padx=17)

# ----------------------- camera ------------------------------
mp_face_mesh=mp.solutions.face_mesh
face_mesh=mp_face_mesh.FaceMesh(max_num_faces=1,refine_landmarks=True,min_detection_confidence=.5,min_tracking_confidence=.5)
cap=cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
if not cap.isOpened(): camera_status.configure(text="● CAMERA ERROR",text_color=RED)


def hud(frame, box, text, color):
    h,w=frame.shape[:2]
    cv2.putText(frame,text,(16,28),cv2.FONT_HERSHEY_SIMPLEX,.58,color,2,cv2.LINE_AA)
    # frame corners
    q=22; m=9
    for x1,y1,x2,y2 in [(m,m,m+q,m),(m,m,m,m+q),(w-m,m,w-m-q,m),(w-m,m,w-m,m+q),(m,h-m,m+q,h-m),(m,h-m,m,h-m-q),(w-m,h-m,w-m-q,h-m),(w-m,h-m,w-m,h-m-q)]:
        cv2.line(frame,(x1,y1),(x2,y2),(255,210,0),2)
    if box:
        x1,y1,x2,y2=box; cv2.rectangle(frame,(x1,y1),(x2,y2),(255,210,0),1)
        q=18
        for x1,y1,x2,y2 in [(x1,y1,x1+q,y1),(x1,y1,x1,y1+q),(x2,y1,x2-q,y1),(x2,y1,x2,y1+q),(x1,y2,x1+q,y2),(x1,y2,x1,y2-q),(x2,y2,x2-q,y2),(x2,y2,x2,y2-q)]: cv2.line(frame,(x1,y1),(x2,y2),(255,210,0),2)

def update_camera():
    global blink_count,yawn_count,closed_frames,blink_candidate,yawn_frames,previous_yawning,alert_count,alarm_on,max_ear,drowsiness_score,last_frame_time
    ret,frame=cap.read()
    if not ret:
        app.after(100,update_camera); return
    frame=cv2.flip(frame,1); h,w=frame.shape[:2]
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); result=face_mesh.process(rgb)
    status="SEARCHING"; color=(0,255,255); box=None
    if monitoring and result.multi_face_landmarks:
        lm=result.multi_face_landmarks[0].landmark
        pts=lambda ids:[(int(lm[i].x*w),int(lm[i].y*h)) for i in ids]
        left,right_eye=pts(LEFT_EYE),pts(RIGHT_EYE); mouth=pts(MOUTH)
        for x,y in left+right_eye+mouth: cv2.circle(frame,(x,y),2,(0,255,0),-1)
        xs=[int(p.x*w) for p in lm]; ys=[int(p.y*h) for p in lm]; box=(max(0,min(xs)-20),max(0,min(ys)-20),min(w,max(xs)+20),min(h,max(ys)+20))
        ear=(ear_value(left)+ear_value(right_eye))/2; mar=mar_value(mouth); max_ear=max(max_ear,ear); ear_history.append(ear); ear_history[:]=ear_history[-70:]
        ear_val.configure(text=f"{ear:.2f}"); max_stat.configure(text=f"{max_ear:.2f}"); draw_ear(f"{ear:.2f}")
        face_status.configure(text="● DETECTED",text_color=GREEN); face_val.configure(text="TRACKING",text_color=GREEN)
        if mar>MAR_THRESHOLD: yawn_frames+=1
        else: yawn_frames=0; previous_yawning=False
        if yawn_frames>=YAWN_FRAMES and not previous_yawning:
            yawn_count+=1; previous_yawning=True; add_log("Yawn Detected")
        yawn_val.configure(text=f"{blink_count} / {yawn_count}")
        if ear<EAR_THRESHOLD:
            closed_frames+=1; status="EYES CLOSED"; color=(0,0,255); eye_status.configure(text="● CLOSED",text_color=RED)
            if closed_frames>=BLINK_MIN_FRAMES: blink_candidate=True
            eye_score=max(0,min(30,(EAR_THRESHOLD-ear)/EAR_THRESHOLD*30)); frame_score=min(70,closed_frames/CLOSED_FRAMES*70); drowsiness_score=int(min(100,eye_score+frame_score))
            col=GREEN if drowsiness_score<30 else (YELLOW if drowsiness_score<60 else RED)
            drow_val.configure(text=f"{drowsiness_score}%",text_color=col); draw_drow(f"{drowsiness_score}%")
            if closed_frames>=CLOSED_FRAMES:
                status="DROWSINESS DETECTED"; color=(0,0,255); alarm_status.configure(text="● ALARM ON",text_color=RED); safe_label.configure(text="⚠ DROWSINESS ALERT",text_color=RED); safe_box.configure(fg_color="#3A0710",border_color=RED)
                status_line.configure(text="⚠  STATUS : DROWSINESS DETECTED",text_color=RED)
                if not alarm_on: alarm_on=True; alert_count+=1; alert_stat.configure(text=str(alert_count)); add_log("DROWSINESS ALERT TRIGGERED")
        else:
            if blink_candidate and closed_frames<CLOSED_FRAMES:
                blink_count+=1; add_log("Blink Detected")
            closed_frames=0; blink_candidate=False; drowsiness_score=0; draw_drow("0%"); drow_val.configure(text="0%",text_color=GREEN)
            eye_status.configure(text="● OPEN",text_color=GREEN); alarm_status.configure(text="● OFF",text_color=GREY); safe_label.configure(text="◇  SYSTEM SAFE",text_color=GREEN); safe_box.configure(fg_color="#062018",border_color=GREEN); status_line.configure(text="✓  STATUS : EYES OPEN  ✓",text_color=GREEN); alarm_on=False
        total_stat.configure(text=str(blink_count)); draw_blink(str(blink_count)); yawn_val.configure(text=f"{blink_count} / {yawn_count}")
        status="TRACKING" if status=="EYES OPEN" else status
    else:
        face_status.configure(text="● NOT DETECTED",text_color=RED); face_val.configure(text="SEARCHING",text_color=YELLOW); eye_status.configure(text="● UNKNOWN",text_color=GREY); status_line.configure(text="STATUS : FACE NOT DETECTED",text_color=YELLOW); draw_drow("0%")
    hud(frame,box,status,color)
    now=time.time(); fps=int(1/max(now-last_frame_time,.001)); last_frame_time=now; fps_val.configure(text=str(fps))
    img=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    bw=max(camera_box.winfo_width()-8,100); bh=max(camera_box.winfo_height()-8,100); ratio=16/9
    dw=bw; dh=int(dw/ratio)
    if dh>bh: dh=bh; dw=int(dh*ratio)
    img=img.resize((max(1,dw),max(1,dh)),Image.Resampling.LANCZOS)
    cimg=ctk.CTkImage(light_image=img,dark_image=img,size=(dw,dh)); camera_label.configure(image=cimg,text=""); camera_label.image=cimg
    camera_status.configure(text="● CAMERA ACTIVE",text_color=GREEN)
    app.after(20,update_camera)


def update_time():
    now=datetime.now(); clock.configure(text=now.strftime("%H:%M:%S")); date_label.configure(text=now.strftime("%d %b %Y").upper()); session_val.configure(text=elapsed_text()); sec=int(time.time()-start_time); drive_stat.configure(text=f"{sec//60:02d}:{sec%60:02d}"); app.after(1000,update_time)

def on_close():
    try: cap.release()
    except: pass
    try: face_mesh.close()
    except: pass
    app.destroy()

# Gauge redraw function aliases need to be defined after canvas creation.
# Initial graph loop and dashboard.
def init_gauges():
    draw_graph()

app.protocol("WM_DELETE_WINDOW",on_close)
update_time(); update_camera(); init_gauges(); app.mainloop()