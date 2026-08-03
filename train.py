import tkinter as tk
from tkinter import ttk
from tkinter import ttk
import cv2, os
import csv
import numpy as np
from PIL import Image, ImageTk
import pandas as pd
import datetime
import time
from config import *

window = tk.Tk()
window.title("Face_Recognition_for_Attendance")

dialog_title = 'QUIT'
dialog_text = 'Are you sure?'

window.configure(background='black')
window.attributes('-fullscreen', True)

# ---------------------------------------------------------------------------
# RESPONSIVE LAYOUT SETUP
# ---------------------------------------------------------------------------
# Instead of hardcoding a 1500x900 canvas and pixel (x, y) positions, we grab
# the ACTUAL screen size at runtime and place every widget using relative
# coordinates (relx/rely = fractions of the window, 0.0 to 1.0). That way the
# UI scales correctly no matter what resolution it's run on.

screen_width = window.winfo_screenwidth()
screen_height = window.winfo_screenheight()

canvas = tk.Canvas(window, width=screen_width, height=screen_height, highlightthickness=0)
canvas.pack(fill="both", expand=True)

# Load and scale the background image to fill the actual screen
try:
    bg_pil = Image.open(BACKGROUND_IMAGE).resize((screen_width, screen_height), Image.LANCZOS)
    img = ImageTk.PhotoImage(bg_pil)
    canvas_bg_id = canvas.create_image(0, 0, anchor='nw', image=img)
except FileNotFoundError:
    canvas_bg_id = None

window.grid_rowconfigure(0, weight=1)
window.grid_columnconfigure(0, weight=1)

# All original coordinates/sizes were designed against a 1500x900 reference
# canvas. We convert every one of those pixel values into a fraction of that
# reference, then apply the fraction via relx/rely so it now scales to
# whatever the real screen size is.

def rx(x):
    """Convert a reference-design x pixel to a relative fraction."""
    return x / REF_WIDTH


def ry(y):
    """Convert a reference-design y pixel to a relative fraction."""
    return y / REF_HEIGHT


border = tk.Label(window, text="Register Student → Capture Images → Train Model | Existing User → Track Images (Press Q to Exit)",
                   bg='Red', fg="yellow", font=('Helvetica', 10, 'bold'), relief="raised")
border.place(relx=0, rely=0, relwidth=1.0, height=22)

message = tk.Label(window, text="FACE RECOGNITION SYSTEM", bg="white", fg="black",
                    font=('times', 35, 'bold'))
message.place(relx=0.22, rely=0.03, relwidth=0.56, relheight=0.08)

lbl = tk.Label(window, text="Enter ID", fg="black", bg="white", font=('times', 15, 'bold'))
lbl.place(relx=0.28, rely=ry(200), relwidth=0.15, relheight=0.05)

txt = tk.Entry(window, bg="white", fg="black", font=('times', 15, 'bold'))
txt.place(relx=0.49, rely=ry(215), relwidth=0.15, relheight=0.04)

lbl2 = tk.Label(window, text="Enter Name", fg="black", bg="white", font=('times', 15, 'bold'))
lbl2.place(relx=0.28, rely=ry(300), relwidth=0.15, relheight=0.05)

txt2 = tk.Entry(window, bg="white", fg="black", font=('times', 15, 'bold'))
txt2.place(relx=0.49, rely=ry(315), relwidth=0.15, relheight=0.04)

lbl3 = tk.Label(window, text="Notification : ", fg="black", bg="white", font=('times', 15, 'bold underline'))
lbl3.place(relx=0.28, rely=ry(400), relwidth=0.15, relheight=0.05)

message = tk.Label(window, text="", bg="white", fg="black", activebackground="yellow", font=('times', 15, 'bold'))
message.place(relx=0.49, rely=ry(400), relwidth=0.22, relheight=0.05)

lbl3b = tk.Label(window, text="Attendance : ", fg="white", bg="Blue", font=('times', 15, 'bold underline'))
lbl3b.place(relx=0.28, rely=ry(720), relwidth=0.15, relheight=0.05)

message2 = tk.Label(window, text="", fg="white", bg="Blue", activeforeground="green", font=('times', 15, 'bold'))
message2.place(relx=0.49, rely=ry(720), relwidth=0.22, relheight=0.05)


def clear():
    txt.delete(0, 'end')
    res = ""
    message.configure(text=res)


def clear2():
    txt2.delete(0, 'end')
    res = ""
    message.configure(text=res)


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        pass

    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass

    return False


def TakeImages():
    student_id = txt.get()
    student_name = txt2.get()

    if not (is_number(student_id) and student_name.isalpha()):
        if not is_number(student_id):
            message.configure(text="Enter Numeric ID")
        else:
            message.configure(text="Enter Alphabetical Name")
        return

    if capture_images(student_id, student_name):
        save_student(student_id, student_name)

def capture_images(student_id, student_name):
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        message.configure(text="Unable to access camera")
        return False
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    sample_count = 0

    while True:
        ret, frame = cam.read()
        if not ret:
            cam.release()
            cv2.destroyAllWindows()
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            sample_count += 1

            image_path = os.path.join(
                TRAINING_IMAGE_DIR,
                f"{student_name}.{student_id}.{sample_count}.jpg"
            )

            cv2.imwrite(image_path, gray[y:y+h, x:x+w])
            if sample_count >= MAX_IMAGES_PER_PERSON:
                break

        cv2.imshow("Frame", frame)

        if cv2.waitKey(100) & 0xFF == ord("q"):
            break

        if sample_count >= MAX_IMAGES_PER_PERSON:
            break

    cam.release()
    cv2.destroyAllWindows()
    return True

def save_student(student_id, student_name):
    with open(STUDENT_DETAILS_FILE, "a+", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([student_id, student_name])

    message.configure(
        text=f"Images Saved for ID: {student_id}  Name: {student_name}"
    )

def TrainImages():
    if train_model():
        message.configure(text="Images Trained Successfully")

def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces, student_ids = getImagesAndLabels(TRAINING_IMAGE_DIR)

    if len(faces) == 0:
        message.configure(text="No training images found")
        return False

    recognizer.train(faces, np.array(student_ids))
    recognizer.save(MODEL_FILE)

    return True

def getImagesAndLabels(path):
    image_paths = [
        os.path.join(path, file_name)
        for file_name in os.listdir(path)
    ]

    faces = []
    student_ids = []

    for image_path in image_paths:
        try:
            image = Image.open(image_path).convert("L")
            image_np = np.array(image, "uint8")

            student_id = int(
                os.path.basename(image_path).split(".")[1]
            )

            faces.append(image_np)
            student_ids.append(student_id)

        except (ValueError, IndexError, OSError):
            # Skip invalid or corrupted files
            continue

    return faces, student_ids

def TrackImages():
    attendance = recognize_faces()

    if attendance is not None:
        save_attendance(attendance)

def recognize_faces():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    detector = cv2.CascadeClassifier(CASCADE_PATH)

    df = pd.read_csv(STUDENT_DETAILS_FILE)

    cam = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    attendance = pd.DataFrame(columns=["Id", "Name", "Date", "Time"])

    while True:
        ret, frame = cam.read()

        if not ret:
            cam.release()
            cv2.destroyAllWindows()
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:

            cv2.rectangle(frame, (x, y), (x + w, y + h), (225, 0, 0), 2)

            student_id, confidence = recognizer.predict(
                gray[y:y+h, x:x+w]
            )

            if confidence < RECOGNITION_THRESHOLD:

                timestamp = datetime.datetime.now()

                date = timestamp.strftime("%Y-%m-%d")
                current_time = timestamp.strftime("%H:%M:%S")

                student_name = df.loc[
                    df["Id"] == student_id,
                    "Name"
                ].values

                display_text = f"{student_id}-{student_name}"

                attendance.loc[len(attendance)] = [
                    student_id,
                    student_name,
                    date,
                    current_time
                ]

            else:
                display_text = "Unknown"

            if confidence > UNKNOWN_THRESHOLD:
                image_path = os.path.join(
                    UNKNOWN_IMAGE_DIR,
                    f"Image{len(os.listdir(UNKNOWN_IMAGE_DIR))+1}.jpg"
                )

                cv2.imwrite(
                    image_path,
                    frame[y:y+h, x:x+w]
                )

            cv2.putText(
                frame,
                display_text,
                (x, y+h),
                font,
                1,
                (255,255,255),
                2
            )

        attendance = attendance.drop_duplicates(
            subset=["Id"],
            keep="first"
        )

        cv2.imshow("Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

    return attendance

def save_attendance(attendance):

    timestamp = datetime.datetime.now()

    date = timestamp.strftime("%Y-%m-%d")
    current_time = timestamp.strftime("%H:%M:%S")

    hour, minute, second = current_time.split(":")

    file_path = os.path.join(
        ATTENDANCE_DIR,
        f"Attendance_{date}_{hour}-{minute}-{second}.csv"
    )

    attendance.to_csv(file_path, index=False)

    message2.configure(text=attendance)

def StudentData():
    student_window = tk.Toplevel(window)
    student_window.title("Student Data")
    student_window.geometry("900x600")
    student_window.configure(bg="white")

    # Title
    title = tk.Label(
        student_window,
        text="STUDENT DATA",
        font=("Helvetica", 18, "bold"),
        bg="navy",
        fg="white"
    )
    title.pack(fill="x")

    # Total Students Label
    total_students = tk.Label(
        student_window,
        text="Total Students : 0",
        font=("Helvetica", 12, "bold"),
        bg="white"
    )
    total_students.pack(pady=10)

    # Table Frame
    table_frame = tk.Frame(student_window, bg="white")
    table_frame.pack(fill="both", expand=True, padx=20, pady=10)

    # Student Table
    columns = ("ID", "Name")

    student_table = ttk.Treeview(
        table_frame,
        columns=columns,
        show="headings",
        height=18
    )

    student_table.heading("ID", text="Student ID")
    student_table.heading("Name", text="Student Name")

    student_table.column("ID", width=200, anchor="center")
    student_table.column("Name", width=500, anchor="center")

    student_table.pack(fill="both", expand=True)
    load_students(student_table, total_students)

def load_students(student_table, total_students):
    # Clear existing rows
    for row in student_table.get_children():
        student_table.delete(row)

    count = 0

    try:
        with open(STUDENT_DETAILS_FILE, "r", newline="") as file:
            reader = csv.reader(file)

            next(reader, None)      # Skip header

            for row in reader:
                if len(row) >= 2:
                    student_table.insert(
                        "",
                        "end",
                        values=(row[0], row[1])
                    )
                    count += 1

        total_students.config(text=f"Total Students : {count}")

    except FileNotFoundError:
        total_students.config(text="Total Students : 0")

clearButton = tk.Button(window, text="Clear", command=clear, fg="black", bg="white",
                         activebackground="Red", font=('times', 15, 'bold'))
clearButton.place(relx=rx(1000), rely=ry(200), relwidth=0.13, relheight=0.045)

clearButton2 = tk.Button(window, text="Clear", command=clear2, fg="black", bg="white",
                          activebackground="Red", font=('times', 15, 'bold'))
clearButton2.place(relx=rx(1000), rely=ry(300), relwidth=0.13, relheight=0.045)

takeImg = tk.Button(window, text="Take Images", command=TakeImages, fg="black", bg="white",
                     activebackground="Red", font=('times', 15, 'bold'))
takeImg.place(relx=rx(200), rely=ry(500), relwidth=0.13, relheight=0.07)

studentData = tk.Button(window, text="Student Data", command=StudentData, fg="black", bg="white",
                         activebackground="Red", font=('times', 15, 'bold'))
studentData.place(relx=rx(200), rely=ry(600), relwidth=0.13, relheight=0.07)

trainImg = tk.Button(window, text="Train Images", command=TrainImages, fg="black", bg="white",
                      activebackground="Red", font=('times', 15, 'bold'))
trainImg.place(relx=rx(500), rely=ry(500), relwidth=0.13, relheight=0.07)

attendanceFiles = tk.Button(window, text="Attendance Files", command=TrainImages, fg="black", bg="white",
                             activebackground="Red", font=('times', 15, 'bold'))
attendanceFiles.place(relx=rx(500), rely=ry(600), relwidth=0.13, relheight=0.07)

trackImg = tk.Button(window, text="Track Images", command=TrackImages, fg="black", bg="white",
                      activebackground="Red", font=('times', 15, 'bold'))
trackImg.place(relx=rx(800), rely=ry(500), relwidth=0.13, relheight=0.07)

analytics = tk.Button(window, text="Analytics", command=TrackImages, fg="black", bg="white",
                       activebackground="Red", font=('times', 15, 'bold'))
analytics.place(relx=rx(800), rely=ry(600), relwidth=0.13, relheight=0.07)

copyWrite = tk.Label(window, text="Atul Kumar",
                      bg="Red", fg="black", activebackground="Blue", font=('times', 12, 'bold'))
copyWrite.place(relx=rx(300), rely=ry(800), relwidth=0.6, relheight=0.08)

quitWindow = tk.Button(window, text="Quit", command=window.destroy, fg="black", bg="white",
                        activebackground="Red", font=('times', 15, 'bold'))
quitWindow.place(relx=rx(1100), rely=ry(500), relwidth=0.13, relheight=0.07)


# ---------------------------------------------------------------------------
# Keep the background image filling the window if it is ever resized (e.g.
# fullscreen toggled off, or run on a system where -fullscreen isn't
# available and the window is resizable instead).
# ---------------------------------------------------------------------------
def on_resize(event):
    global img, canvas_bg_id
    if canvas_bg_id is None:
        return
    if event.width < 10 or event.height < 10:
        return
    try:
        resized = Image.open(BACKGROUND_IMAGE).resize((event.width, event.height), Image.LANCZOS)
        img = ImageTk.PhotoImage(resized)
        canvas.itemconfig(canvas_bg_id, image=img)
    except FileNotFoundError:
        pass


canvas.bind("<Configure>", on_resize)

# Allow Escape to exit fullscreen/quit, since there's no window chrome to close it otherwise
window.bind("<Escape>", lambda e: window.destroy())

window.mainloop()
