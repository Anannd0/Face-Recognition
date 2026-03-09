import cv2
import pickle
import numpy as np
import os
import tkinter as tk
from tkinter import simpledialog, messagebox
from PIL import Image, ImageTk
from sklearn.neighbors import KNeighborsClassifier


DATA_DIR = 'data'
NAMES_FILE = os.path.join(DATA_DIR, 'names.pkl')
FACE_FILE = os.path.join(DATA_DIR, 'face_data.pkl')
IMG_SIZE = (50, 50)
SAMPLES_NEEDED = 100
SAMPLE_INTERVAL = 10
K_NEIGHBORS = 5
UNKNOWN_DISTANCE_THRESHOLD = 6000


class FaceRecognitionApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition System")
        self.root.geometry("900x600")

        os.makedirs(DATA_DIR, exist_ok=True)

        self.video = cv2.VideoCapture(0)
        self.facedetect = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self.face_data, self.names = self.load_dataset()
        self.knn = None

        if self.face_data is not None and self.names is not None:
            if len(self.face_data) > 0:
                self.knn = self.build_classifier()

        self.running = False
        self.registering = False   # NEW FLAG

#Basic Userrr Interfacee
        self.video_label = tk.Label(root)
        self.video_label.pack()

        self.status_label = tk.Label(root, text="System Ready", font=("Arial", 14))
        self.status_label.pack(pady=10)

        btn_frame = tk.Frame(root)
        btn_frame.pack()

        tk.Button(btn_frame, text="Start Recognition",
                  command=self.start_recognition,
                  width=20).grid(row=0, column=0, padx=10)

        tk.Button(btn_frame, text="Register New Person",
                  command=self.manual_register,
                  width=20).grid(row=0, column=1, padx=10)

        tk.Button(btn_frame, text="Exit",
                  command=self.close,
                  width=20).grid(row=0, column=2, padx=10)

        # NEW BUTTONS
        tk.Button(btn_frame, text="Stop Registration",
                  command=self.stop_registration,
                  width=20).grid(row=1, column=0, padx=10, pady=10)

        tk.Button(btn_frame, text="Manage Users",
                  command=self.manage_users,
                  width=20).grid(row=1, column=1, padx=10, pady=10)

        self.update_frame()

#Data SEts

    def load_dataset(self):
        if os.path.exists(FACE_FILE) and os.path.exists(NAMES_FILE):
            with open(FACE_FILE, 'rb') as f:
                face_data = pickle.load(f)
            with open(NAMES_FILE, 'rb') as f:
                names = pickle.load(f)
            return face_data, names
        return None, None

    def save_dataset(self):
        with open(FACE_FILE, 'wb') as f:
            pickle.dump(self.face_data, f)
        with open(NAMES_FILE, 'wb') as f:
            pickle.dump(self.names, f)

    def build_classifier(self):
        knn = KNeighborsClassifier(
            n_neighbors=min(K_NEIGHBORS, len(set(self.names)))
        )
        knn.fit(self.face_data, self.names)
        return knn

#Recognition Part

    def start_recognition(self):
        if self.knn is None:
            messagebox.showinfo("Info", "No dataset found. Please register first.")
            return
        self.running = True
        self.status_label.config(text="Recognition Running")

#Registrationn

    def manual_register(self):
        name = simpledialog.askstring("Register", "Enter name:")
        if not name:
            return
        self.collect_samples(name)

    def stop_registration(self):
        self.registering = False
        self.status_label.config(text="Registration Stopped")

    def collect_samples(self, name):
        samples = []
        frame_count = 0
        self.registering = True

        self.status_label.config(text=f"Registering {name}...")

        while len(samples) < SAMPLES_NEEDED and self.registering:
            ret, frame = self.video.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.facedetect.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                crop = frame[y:y+h, x:x+w]
                resized = cv2.resize(crop, IMG_SIZE).flatten()

                frame_count += 1
                if frame_count % SAMPLE_INTERVAL == 0:
                    samples.append(resized)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 140, 0), 2)

            cv2.imshow("Registering...", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()
        self.registering = False

        if len(samples) == 0:
            messagebox.showerror("Error", "No samples collected.")
            return

        samples = np.array(samples)

        if self.face_data is None:
            self.face_data = samples
            self.names = [name] * len(samples)
        else:
            self.face_data = np.vstack([self.face_data, samples])
            self.names += [name] * len(samples)

        self.save_dataset()
        self.knn = self.build_classifier()

        self.status_label.config(text=f"{name} registered successfully!")

#Management of the users

    def manage_users(self):
        if self.names is None or len(self.names) == 0:
            messagebox.showinfo("Info", "No users registered.")
            return

        unique_names = list(set(self.names))

        top = tk.Toplevel(self.root)
        top.title("Manage Users")
        top.geometry("300x300")

        listbox = tk.Listbox(top)
        listbox.pack(fill=tk.BOTH, expand=True)

        for name in unique_names:
            listbox.insert(tk.END, name)

        def delete_user():
            selected = listbox.curselection()
            if not selected:
                return

            user_to_delete = listbox.get(selected[0])

            indices = [i for i, n in enumerate(self.names) if n != user_to_delete]

            self.face_data = self.face_data[indices]
            self.names = [self.names[i] for i in indices]

            self.save_dataset()

            if len(self.names) > 0:
                self.knn = self.build_classifier()
            else:
                self.knn = None
                self.face_data = None
                self.names = None

            messagebox.showinfo("Deleted", f"{user_to_delete} removed.")
            top.destroy()

        tk.Button(top, text="Delete Selected",
                  command=delete_user).pack(pady=10)

#Frame Updatess

    def update_frame(self):
        ret, frame = self.video.read()
        if not ret:
            return

        display_frame = frame.copy()

        if self.running and self.knn is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.facedetect.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                crop = frame[y:y+h, x:x+w]
                resized = cv2.resize(crop, IMG_SIZE).flatten().reshape(1, -1)

                distances, _ = self.knn.kneighbors(resized, n_neighbors=1)
                label = self.knn.predict(resized)[0]

                if distances[0][0] > UNKNOWN_DISTANCE_THRESHOLD:
                    label = "Unknown"

                color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)

                cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(display_frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(10, self.update_frame)

#Closure of this Godly Code

    def close(self):
        self.video.release()
        cv2.destroyAllWindows()
        self.root.destroy()


#Runnn

root = tk.Tk()
app = FaceRecognitionApp(root)
root.mainloop()