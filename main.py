import os
import sys
import time
import traceback
import numpy as np
import cv2
from itertools import count
from PIL import ImageTk, Image
import PIL.Image
import speech_recognition as sr
import pyttsx3

# Tkinter import
try:
    import tkinter as tk
    from tkinter import Label, END
except Exception:
    import Tkinter as tk
    from Tkinter import Label, END

# Constants
IMAGE_X, IMAGE_Y = 64, 64
MODEL_PATH_H5 = "model.h5"
MODEL_PATH_SAVED = "saved_model_dir"

classifier = None

def try_load_model():
    """Attempt to load the model. If fails, classifier remains None."""
    global classifier
    try_paths = []
    if os.path.isdir(MODEL_PATH_SAVED):
        try_paths.append(MODEL_PATH_SAVED)
    if os.path.isfile(MODEL_PATH_H5):
        try_paths.append(MODEL_PATH_H5)

    if not try_paths:
        print("No model found (model.h5 or saved_model_dir). Running with heuristic fallback.")
        classifier = None
        return

    for p in try_paths:
        try:
            print(f"Attempting to load model from: {p}")
            from tensorflow.keras.models import load_model
            classifier = load_model(p, compile=False)
            print(f"Loaded model from: {p}")
            return
        except Exception as e:
            print(f"Failed to load model from {p}: {e}")
            traceback.print_exc()
            classifier = None
            continue

    print("Could not load any model; using heuristic fallback predictor.")
    classifier = None

# attempt to load at startup
try_load_model()

def heuristic_predict_from_mask(mask_path):
    """
    Heuristic predictor for demo purposes.
    Takes a grayscale/binary mask image path (tmp1.png) and produces a single char or ''.
    This is intentionally simple — it's a deterministic fallback so the app can demo.
    """
    try:
        if not os.path.isfile(mask_path):
            return ''
        img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return ''
        # ensure binary
        _, bw = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY)
        # compute area (number of white pixels)
        area = int(cv2.countNonZero(bw))
        h, w = bw.shape
        # bounding box of largest contour
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return ''
        c = max(contours, key=cv2.contourArea)
        x, y, ww, hh = cv2.boundingRect(c)
        aspect = float(ww) / float(hh+1e-6)
        area_ratio = area / float(w * h + 1e-6)
        # centroid
        M = cv2.moments(c)
        cx = (M['m10'] / M['m00']) if M['m00'] != 0 else w//2

        # Heuristic rules (tuned for demo only)
        # These rules are arbitrary and intended to give deterministic outputs
        if area < 50:
            return 'I'    # small stroke / tiny region
        if area_ratio > 0.45 and aspect > 0.9:
            return 'O'    # big round-ish region (e.g., open palm)
        if aspect < 0.5 and area_ratio > 0.05:
            return 'L'    # tall narrow shape
        # centroid left/right
        if cx < w * 0.33:
            return 'A'
        if cx > w * 0.66:
            return 'C'
        # fallback medium shapes -> 'E'
        return 'E'
    except Exception as e:
        print("Heuristic predictor error:", e)
        traceback.print_exc()
        return ''

def give_char():
    """Return predicted character from tmp1.png using the ML model if available else use heuristic."""
    global classifier
    tmpfile = 'tmp1.png'
    if classifier is not None:
        try:
            # try using tensorflow.keras preprocessing
            try:
                from tensorflow.keras.preprocessing import image
            except Exception:
                from keras.preprocessing import image
            test_image = image.load_img(tmpfile, target_size=(IMAGE_X, IMAGE_Y))
            test_image = image.img_to_array(test_image)
            test_image = np.expand_dims(test_image, axis=0)
            result = classifier.predict(test_image)
            chars = "ABCDEFGHIJKMNOPQRSTUVWXYZ"
            indx = int(np.argmax(result[0]))
            if 0 <= indx < len(chars):
                return chars[indx]
            return ''
        except Exception as e:
            print("Model prediction failed; falling back to heuristic. Error:", e)
            traceback.print_exc()
            return heuristic_predict_from_mask(tmpfile)
    else:
        # use heuristic fallback
        return heuristic_predict_from_mask(tmpfile)

def check_sim(i, file_map):
    for item in file_map:
        for word in file_map[item]:
            if i == word:
                return 1, item
    return -1, ""

# asset paths (original repo used Linux paths) — you can edit these to your Windows paths
op_dest = "./filtered_data/"    # adjust if you have the GIF mappings locally
alpha_dest = "./alphabet/"      # adjust if you have alphabet gifs locally

# Build file_map if directory exists
editFiles = []
if os.path.isdir(op_dest):
    for item in os.listdir(op_dest):
        if item.lower().endswith(".webp") or item.lower().endswith(".gif"):
            editFiles.append(item)
else:
    print(f"Note: op_dest path does not exist: {op_dest}. Voice->Sign GIF mappings may be missing.")

file_map = {}
for i in editFiles:
    tmp = i.replace(".webp", "").replace(".gif", "")
    tmp = tmp.split()
    file_map[i] = tmp

def func(a):
    """Convert phrase into GIF frames (same logic as original, but robust to missing files)."""
    all_frames = []
    final = PIL.Image.new('RGB', (380, 260))
    words = a.split()
    for i in words:
        flag, sim = check_sim(i, file_map)
        if flag == -1:
            for j in i:
                try:
                    im = PIL.Image.open(os.path.join(alpha_dest, f"{str(j).lower()}_small.gif"))
                except Exception:
                    print("Alphabet file missing for:", j, "in", alpha_dest)
                    continue
                frameCnt = getattr(im, "n_frames", 1)
                for frame_cnt in range(frameCnt):
                    im.seek(frame_cnt)
                    im.save("tmp.png")
                    img = cv2.imread("tmp.png")
                    if img is None:
                        continue
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (380, 260))
                    im_arr = PIL.Image.fromarray(img)
                    for itr in range(15):
                        all_frames.append(im_arr)
        else:
            try:
                im = PIL.Image.open(os.path.join(op_dest, sim))
            except Exception:
                print("GIF file missing for:", sim, "in", op_dest)
                continue
            im.info.pop('background', None)
            im.save('tmp.gif', 'gif', save_all=True)
            im = PIL.Image.open("tmp.gif")
            frameCnt = getattr(im, "n_frames", 1)
            for frame_cnt in range(frameCnt):
                im.seek(frame_cnt)
                im.save("tmp.png")
                img = cv2.imread("tmp.png")
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (380, 260))
                im_arr = PIL.Image.fromarray(img)
                all_frames.append(im_arr)
    if all_frames:
        final.save("out.gif", save_all=True, append_images=all_frames, duration=100, loop=0)
    return all_frames

# GUI code (kept largely same but with robustness)
img_counter = 0
img_text = ''

class Tk_Manage(tk.Tk):
    def __init__(self, *args, **kwargs):
        tk.Tk.__init__(self, *args, **kwargs)
        container = tk.Frame(self)
        container.pack(side="top", fill="both", expand=True)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)
        self.frames = {}
        for F in (StartPage, VtoS, StoV):
            frame = F(container, self)
            self.frames[F] = frame
            frame.grid(row=0, column=0, sticky="nsew")
        self.show_frame(StartPage)

    def show_frame(self, cont):
        frame = self.frames[cont]
        frame.tkraise()

class StartPage(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        label = tk.Label(self, text="Two Way Sign Langage Translator", font=("Verdana", 12))
        label.pack(pady=10, padx=10)
        button = tk.Button(self, text="Voice to Sign", command=lambda: controller.show_frame(VtoS))
        button.pack()
        button2 = tk.Button(self, text="Sign to Voice", command=lambda: controller.show_frame(StoV))
        button2.pack()
        try:
            load = PIL.Image.open("Two Way Sign Language Translator.png")
            load = load.resize((620, 450))
            render = ImageTk.PhotoImage(load)
            img = Label(self, image=render)
            img.image = render
            img.place(x=100, y=200)
        except Exception:
            pass  # optional splash image absent is okay

class VtoS(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        label = tk.Label(self, text="Voice to Sign", font=("Verdana", 12))
        label.pack(pady=10, padx=10)
        self.cnt = 0
        self.gif_frames = []
        self.inputtxt = None
        gif_box = tk.Label(self)

        button1 = tk.Button(self, text="Back to Home", command=lambda: controller.show_frame(StartPage))
        button1.pack()
        button2 = tk.Button(self, text="Sign to Voice", command=lambda: controller.show_frame(StoV))
        button2.pack()

        def gif_stream():
            if self.cnt >= len(self.gif_frames):
                return
            img = self.gif_frames[self.cnt]
            self.cnt += 1
            imgtk = ImageTk.PhotoImage(image=img)
            gif_box.imgtk = imgtk
            gif_box.configure(image=imgtk)
            gif_box.after(50, gif_stream)

        def hear_voice():
            try:
                store = sr.Recognizer()
                with sr.Microphone() as s:
                    audio_input = store.record(s, duration=6)
                    try:
                        text_output = store.recognize_google(audio_input)
                        self.inputtxt.insert(END, text_output)
                    except Exception:
                        print("Error hearing voice (recognition).")
                        self.inputtxt.insert(END, '')
            except Exception as e:
                print("Microphone error or SpeechRecognition issue:", e)

        def Take_input():
            INPUT = self.inputtxt.get("1.0", "end-1c")
            print("Input text:", INPUT)
            self.gif_frames = func(INPUT)
            self.cnt = 0
            gif_stream()
            gif_box.place(x=400, y=160)

        l = tk.Label(self, text="Enter Text or Voice:")
        l1 = tk.Label(self, text="OR")
        self.inputtxt = tk.Text(self, height=4, width=25)
        voice_button = tk.Button(self, height=2, width=20, text="Record Voice", command=hear_voice)
        voice_button.place(x=50, y=180)
        Display = tk.Button(self, height=2, width=20, text="Convert", command=Take_input)
        l.place(x=50, y=160)
        l1.place(x=115, y=230)
        self.inputtxt.place(x=50, y=250)
        Display.pack()

class StoV(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        label = tk.Label(self, text="Sign to Voice", font=("Verdana", 12))
        label.pack(pady=10, padx=10)
        button1 = tk.Button(self, text="Back to Home", command=lambda: controller.show_frame(StartPage))
        button1.pack()
        button2 = tk.Button(self, text="Voice to Sign", command=lambda: controller.show_frame(VtoS))
        button2.pack()
        self.disp_txt = tk.Text(self, height=4, width=25)

        def start_video():
            video_frame = tk.Label(self)
            cam = cv2.VideoCapture(0)

            global img_counter
            img_counter = 0
            global img_text
            img_text = ''

            def video_stream():
                global img_text
                global img_counter
                if img_counter > 10000:   # long running; user can close app manually
                    cam.release()
                    return None
                img_counter += 1
                ret, frame = cam.read()
                if not ret:
                    return
                frame = cv2.flip(frame, 1)
                img = cv2.rectangle(frame, (425, 100), (625, 300), (0, 255, 0), thickness=2)
                imcrop = img[102:298, 427:623]
                # convert to HSV and threshold similar to original
                try:
                    hsv = cv2.cvtColor(imcrop, cv2.COLOR_BGR2HSV)
                    lower_blue = np.array([35, 10, 0])
                    upper_blue = np.array([160, 230, 255])
                    mask = cv2.inRange(hsv, lower_blue, upper_blue)
                except Exception:
                    # if conversion fails, use simple grayscale-threshold fallback
                    gray = cv2.cvtColor(imcrop, cv2.COLOR_BGR2GRAY)
                    _, mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

                cv2.putText(frame, img_text, (30, 400), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (0, 255, 0))
                img_name = "tmp1.png"
                save_img = cv2.resize(mask, (IMAGE_X, IMAGE_Y))
                cv2.imwrite(img_name, save_img)

                tmp_text = img_text[0:] if len(img_text) > 0 else ''
                new_char = give_char()
                img_text = new_char if new_char is not None else ''
                if tmp_text != img_text and tmp_text != '':
                    print("Detected:", tmp_text)
                    self.disp_txt.insert(END, tmp_text)

                img_pil = PIL.Image.fromarray(frame)
                imgtk = ImageTk.PhotoImage(image=img_pil)
                video_frame.imgtk = imgtk
                video_frame.configure(image=imgtk)
                video_frame.after(10, video_stream)  # small delay to keep UI responsive

            video_stream()
            self.disp_txt.pack()
            video_frame.pack()

        start_vid = tk.Button(self, height=2, width=20, text="Start Video", command=start_video)
        start_vid.pack()

if __name__ == "__main__":
    app = Tk_Manage()
    app.geometry("800x750")
    app.mainloop()
