import tkinter as tk
from tkinter import Message, Text
import cv2, os
import shutil
import csv
import numpy as np
from PIL import Image, ImageTk
import pandas as pd
import datetime
import time
import tkinter.ttk as ttk
import tkinter.font as font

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
    bg_pil = Image.open("p1.jpg").resize((screen_width, screen_height), Image.LANCZOS)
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
REF_W, REF_H = 1500, 900

def rx(x):
    """Convert a reference-design x pixel to a relative fraction."""
    return x / REF_W


def ry(y):
    """Convert a reference-design y pixel to a relative fraction."""
    return y / REF_H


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
    Id = (txt.get())
    name = (txt2.get())
    if (is_number(Id) and name.isalpha()):
        cam = cv2.VideoCapture(0)
        harcascadePath = "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(harcascadePath)
        sampleNum = 0
        while (True):
            ret, img = cam.read()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                sampleNum = sampleNum + 1
                cv2.imwrite("TrainingImage\\ " + name + "." + Id + '.' + str(sampleNum) + ".jpg", gray[y:y + h, x:x + w])
                cv2.imshow('frame', img)
            if cv2.waitKey(100) & 0xFF == ord('q'):
                break
            elif sampleNum > 60:
                break
        cam.release()
        cv2.destroyAllWindows()
        res = "Images Saved for ID : " + Id + " Name : " + name
        row = [Id, name]
        with open('StudentDetails\\StudentDetails.csv', 'a+') as csvFile:
            writer = csv.writer(csvFile)
            writer.writerow(row)
        csvFile.close()
        message.configure(text=res)
    else:
        if (is_number(Id)):
            res = "Enter Alphabetical Name"
            message.configure(text=res)
        if (name.isalpha()):
            res = "Enter Numeric Id"
            message.configure(text=res)


def TrainImages():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    harcascadePath = "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(harcascadePath)
    faces, Id = getImagesAndLabels("TrainingImage")
    recognizer.train(faces, np.array(Id))
    recognizer.save("face-trainner.yml")
    res = "Image Trained"
    message.configure(text=res)


def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faces = []
    Ids = []
    for imagePath in imagePaths:
        pilImage = Image.open(imagePath).convert('L')
        imageNp = np.array(pilImage, 'uint8')
        Id = int(os.path.split(imagePath)[-1].split(".")[1])
        faces.append(imageNp)
        Ids.append(Id)
    return faces, Ids


def TrackImages():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("face-trainner.yml")
    harcascadePath = "haarcascade_frontalface_default.xml"
    faceCascade = cv2.CascadeClassifier(harcascadePath)
    df = pd.read_csv("StudentDetails\\StudentDetails.csv")
    cam = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    col_names = ['Id', 'Name', 'Date', 'Time']
    attendance = pd.DataFrame(columns=col_names)
    while True:
        ret, im = cam.read()
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.2, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(im, (x, y), (x + w, y + h), (225, 0, 0), 2)
            Id, conf = recognizer.predict(gray[y:y + h, x:x + w])
            if (conf < 50):
                ts = time.time()
                date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
                timeStamp = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
                aa = df.loc[df['Id'] == Id]['Name'].values
                tt = str(Id) + "-" + aa
                attendance.loc[len(attendance)] = [Id, aa, date, timeStamp]
            else:
                Id = 'Unknown'
                tt = str(Id)
            if (conf > 75):
                noOfFile = len(os.listdir("ImagesUnknown")) + 1
                cv2.imwrite("ImagesUnknown\\Image" + str(noOfFile) + ".jpg", im[y:y + h, x:x + w])
            cv2.putText(im, str(tt), (x, y + h), font, 1, (255, 255, 255), 2)
        attendance = attendance.drop_duplicates(subset=['Id'], keep='first')
        cv2.imshow('im', im)
        if (cv2.waitKey(1) == ord('q')):
            break
    ts = time.time()
    date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
    timeStamp = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
    Hour, Minute, Second = timeStamp.split(":")
    fileName = "Attendance\\Attendance_" + date + "_" + Hour + "-" + Minute + "-" + Second + ".csv"
    attendance.to_csv(fileName, index=False)
    cam.release()
    cv2.destroyAllWindows()
    res = attendance
    message2.configure(text=res)


clearButton = tk.Button(window, text="Clear", command=clear, fg="black", bg="white",
                         activebackground="Red", font=('times', 15, 'bold'))
clearButton.place(relx=rx(1000), rely=ry(200), relwidth=0.13, relheight=0.045)

clearButton2 = tk.Button(window, text="Clear", command=clear2, fg="black", bg="white",
                          activebackground="Red", font=('times', 15, 'bold'))
clearButton2.place(relx=rx(1000), rely=ry(300), relwidth=0.13, relheight=0.045)

takeImg = tk.Button(window, text="Take Images", command=TakeImages, fg="black", bg="white",
                     activebackground="Red", font=('times', 15, 'bold'))
takeImg.place(relx=rx(200), rely=ry(500), relwidth=0.13, relheight=0.07)

studentData = tk.Button(window, text="Student Data", command=TakeImages, fg="black", bg="white",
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
        resized = Image.open("p1.jpg").resize((event.width, event.height), Image.LANCZOS)
        img = ImageTk.PhotoImage(resized)
        canvas.itemconfig(canvas_bg_id, image=img)
    except FileNotFoundError:
        pass


canvas.bind("<Configure>", on_resize)

# Allow Escape to exit fullscreen/quit, since there's no window chrome to close it otherwise
window.bind("<Escape>", lambda e: window.destroy())

window.mainloop()
