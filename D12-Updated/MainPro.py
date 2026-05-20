import customtkinter as ctk
from tkinter import filedialog
from tkinter import messagebox
import sqlite3
import os
import cv2
import numpy as np
from PIL import Image, ImageTk
from roboflow import Roboflow
import supervision as sv
import matplotlib.pyplot as plt

# === Roboflow Setup ===
rf = Roboflow(api_key="GBXneGBgt2OeLyBC5BSJ")
project = rf.workspace().project("satellite-crops-vv6cg-n8ilt")
model = project.version(3).model

# === Database Setup ===
conn = sqlite3.connect("users.db")
cur = conn.cursor()
cur.execute('''CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    password TEXT,
    phone TEXT,
    email TEXT,
    gender TEXT,
    address TEXT)''')
conn.commit()

# === App Theme Setup ===
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class TOUKApp:
    def __init__(self):
        self.root = ctk.CTk()
        self.root.title("TOUK Detection Login")
        self.root.geometry("700x500")
        self.root.resizable(False, False)

        # === Background Image ===
        self.bg_image = Image.open("bg.jpg").resize((700, 500))
        self.bg_photo = ImageTk.PhotoImage(self.bg_image)

        self.bg_label = ctk.CTkLabel(self.root, image=self.bg_photo, text="")
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        self.login_frame()

        self.root.mainloop()

    def login_frame(self):
        self.clear_widgets()

        frame = ctk.CTkFrame(self.root, corner_radius=20)
        frame.place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(frame, text="Login", font=("Arial", 22)).pack(pady=10)
        self.username_entry = ctk.CTkEntry(frame, placeholder_text="Username", width=200)
        self.username_entry.pack(pady=5)
        self.password_entry = ctk.CTkEntry(frame, placeholder_text="Password", show="*", width=200)
        self.password_entry.pack(pady=5)

        ctk.CTkButton(frame, text="Login", command=self.login_user).pack(pady=10)
        ctk.CTkButton(frame, text="Register", command=self.register_frame).pack(pady=5)

    def register_frame(self):
        self.clear_widgets()

        frame = ctk.CTkFrame(self.root, corner_radius=20)
        frame.place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(frame, text="Register", font=("Arial", 22)).pack(pady=10)
        self.reg_username = ctk.CTkEntry(frame, placeholder_text="Username")
        self.reg_username.pack(pady=5)
        self.reg_password = ctk.CTkEntry(frame, placeholder_text="Password", show="*")
        self.reg_password.pack(pady=5)
        self.reg_phone = ctk.CTkEntry(frame, placeholder_text="Phone")
        self.reg_phone.pack(pady=5)
        self.reg_email = ctk.CTkEntry(frame, placeholder_text="Email")
        self.reg_email.pack(pady=5)
        self.reg_gender = ctk.CTkEntry(frame, placeholder_text="Gender")
        self.reg_gender.pack(pady=5)
        self.reg_address = ctk.CTkEntry(frame, placeholder_text="Address")
        self.reg_address.pack(pady=5)

        ctk.CTkButton(frame, text="Submit", command=self.register_user).pack(pady=10)
        ctk.CTkButton(frame, text="Back to Login", command=self.login_frame).pack()

    def main_app(self):
        self.clear_widgets()
        frame = ctk.CTkFrame(self.root, corner_radius=20)
        frame.place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(frame, text="Upload Image for TOUK Detection", font=("Arial", 18)).pack(pady=20)
        ctk.CTkButton(frame, text="Upload Image", command=self.detect_image).pack(pady=10)

    def clear_widgets(self):
        for widget in self.root.winfo_children():
            widget.destroy()

        # Keep background image
        self.bg_label = ctk.CTkLabel(self.root, image=self.bg_photo, text="")
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)

    def login_user(self):
        username = self.username_entry.get()
        password = self.password_entry.get()

        cur.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
        if cur.fetchone():
            messagebox.showinfo("Success", f"Welcome {username}")
            self.main_app()
        else:
            messagebox.showerror("Error", "Invalid credentials")

    def register_user(self):
        data = (
            self.reg_username.get(), self.reg_password.get(), self.reg_phone.get(),
            self.reg_email.get(), self.reg_gender.get(), self.reg_address.get()
        )

        if not all(data):
            messagebox.showerror("Error", "All fields required")
            return

        try:
            cur.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)", data)
            conn.commit()
            messagebox.showinfo("Success", "Registration complete")
            self.login_frame()
        except sqlite3.IntegrityError:
            messagebox.showerror("Error", "Username already exists")

    def detect_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png")])
        if not path:
            return

        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("Error", "Image failed to load.")
            return

        result = model.predict(path, confidence=40, overlap=30).json()
        preds = result["predictions"]

        xyxy, confs, class_ids, labels = [], [], [], []

        for p in preds:
            x1 = int(p["x"] - p["width"] / 2)
            y1 = int(p["y"] - p["height"] / 2)
            x2 = int(p["x"] + p["width"] / 2)
            y2 = int(p["y"] + p["height"] / 2)
            xyxy.append([x1, y1, x2, y2])
            confs.append(p["confidence"])
            class_ids.append(0)
            labels.append(p["class"])

        if not xyxy:
            annotated = image.copy()
            cv2.putText(annotated, "No objects detected", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        else:
            detections = sv.Detections(xyxy=np.array(xyxy), confidence=np.array(confs), class_id=np.array(class_ids))
            box_annotator = sv.BoxAnnotator()
            label_annotator = sv.LabelAnnotator()
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            annotated = box_annotator.annotate(scene=image_rgb.copy(), detections=detections)
            annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
            annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)

        cv2.imwrite("touk_output.jpg", annotated)
        plt.figure(figsize=(8, 8))
        plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.title("TOUK Detection Results")
        plt.show()


if __name__ == "__main__":
    TOUKApp()


# from roboflow import Roboflow
# import supervision as sv
# import cv2
# import matplotlib.pyplot as plt
# import numpy as np
# import os

# # === Step 1: Initialize Roboflow API ===
# rf = Roboflow(api_key="GBXneGBgt2OeLyBC5BSJ")
# project = rf.workspace().project("touk")
# model = project.version(3).model

# # === Step 2: Load Image ===
# image_path = "1.jpg"
# if not os.path.exists(image_path):
#     raise FileNotFoundError(f"❌ Image '{image_path}' not found.")

# image = cv2.imread(image_path)
# if image is None:
#     raise ValueError("❌ Could not load the image. Check the file format.")

# # === Step 3: Run Roboflow Prediction ===
# result = model.predict(image_path, confidence=40, overlap=30).json()
# predictions = result["predictions"]

# # === Step 4: Parse Predictions ===
# xyxy = []
# confidences = []
# class_ids = []
# labels = []

# for pred in predictions:
#     x1 = int(pred["x"] - pred["width"] / 2)
#     y1 = int(pred["y"] - pred["height"] / 2)
#     x2 = int(pred["x"] + pred["width"] / 2)
#     y2 = int(pred["y"] + pred["height"] / 2)

#     xyxy.append([x1, y1, x2, y2])
#     confidences.append(pred["confidence"])
#     class_ids.append(0)
#     labels.append(pred["class"])

# # === Step 5: Handle Empty Predictions ===
# if not xyxy:
#     print("⚠️ No objects detected. Annotating image with default message.")
#     annotated_image = image.copy()
#     cv2.putText(annotated_image, "No objects detected", (30, 30),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
# else:
#     # === Step 6: Build Detections Object ===
#     detections = sv.Detections(
#         xyxy=np.array(xyxy),
#         confidence=np.array(confidences),
#         class_id=np.array(class_ids)
#     )

#     # === Step 7: Annotate Image ===
#     box_annotator = sv.BoxAnnotator()
#     label_annotator = sv.LabelAnnotator()

#     image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#     annotated_image = box_annotator.annotate(
#         scene=image_rgb.copy(), detections=detections
#     )
#     annotated_image = label_annotator.annotate(
#         scene=annotated_image, detections=detections, labels=labels
#     )
#     annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)

# # === Step 8: Display Annotated Image ===
# plt.figure(figsize=(10, 10))
# plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
# plt.axis("off")
# plt.title("TOUK Detection Results")
# plt.show()

# # === Step 9: Save Output ===
# cv2.imwrite("touk_output.jpg", annotated_image)
# print("✅ Annotated image saved as 'touk_output.jpg'")



# import tkinter as tk
# from tkinter import messagebox, filedialog
# import sqlite3
# import cv2
# import numpy as np
# import os
# from roboflow import Roboflow
# import supervision as sv
# import matplotlib.pyplot as plt

# # === Database Setup ===
# conn = sqlite3.connect("users.db")
# cur = conn.cursor()
# cur.execute('''CREATE TABLE IF NOT EXISTS users (
#     username TEXT PRIMARY KEY,
#     password TEXT,
#     phone TEXT,
#     email TEXT,
#     gender TEXT,
#     address TEXT)''')
# conn.commit()


# # === Roboflow Setup ===
# rf = Roboflow(api_key="GBXneGBgt2OeLyBC5BSJ")
# project = rf.workspace().project("touk")
# model = project.version(3).model


# # === Register Function ===
# def register_user():
#     username = entry_username.get()
#     password = entry_password.get()
#     phone = entry_phone.get()
#     email = entry_email.get()
#     gender = entry_gender.get()
#     address = entry_address.get()

#     if not all([username, password, phone, email, gender, address]):
#         messagebox.showerror("Error", "All fields are required")
#         return

#     try:
#         cur.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)", 
#                     (username, password, phone, email, gender, address))
#         conn.commit()
#         messagebox.showinfo("Success", "Registration successful")
#         register_window.destroy()
#     except sqlite3.IntegrityError:
#         messagebox.showerror("Error", "Username already exists")


# # === Login Function ===
# def login_user():
#     username = login_username.get()
#     password = login_password.get()

#     cur.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
#     result = cur.fetchone()

#     if result:
#         messagebox.showinfo("Success", f"Welcome {username}")
#         login_window.destroy()
#         open_main_app()
#     else:
#         messagebox.showerror("Error", "Invalid credentials")


# # === Image Detection Function ===
# def detect_image():
#     file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
#     if not file_path:
#         return

#     image = cv2.imread(file_path)
#     if image is None:
#         messagebox.showerror("Error", "Failed to load image.")
#         return

#     result = model.predict(file_path, confidence=40, overlap=30).json()
#     predictions = result["predictions"]

#     xyxy, confidences, class_ids, labels = [], [], [], []

#     for pred in predictions:
#         x1 = int(pred["x"] - pred["width"] / 2)
#         y1 = int(pred["y"] - pred["height"] / 2)
#         x2 = int(pred["x"] + pred["width"] / 2)
#         y2 = int(pred["y"] + pred["height"] / 2)

#         xyxy.append([x1, y1, x2, y2])
#         confidences.append(pred["confidence"])
#         class_ids.append(0)
#         labels.append(pred["class"])

#     if not xyxy:
#         annotated_image = image.copy()
#         cv2.putText(annotated_image, "No objects detected", (30, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
#     else:
#         detections = sv.Detections(
#             xyxy=np.array(xyxy),
#             confidence=np.array(confidences),
#             class_id=np.array(class_ids)
#         )

#         box_annotator = sv.BoxAnnotator()
#         label_annotator = sv.LabelAnnotator()

#         image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#         annotated_image = box_annotator.annotate(scene=image_rgb.copy(), detections=detections)
#         annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)
#         annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)

#     cv2.imwrite("touk_output.jpg", annotated_image)

#     # Display Image
#     plt.figure(figsize=(8, 8))
#     plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
#     plt.axis("off")
#     plt.title("TOUK Detection Results")
#     plt.show()


# # === Main App Window ===
# def open_main_app():
#     app = tk.Tk()
#     app.title("TOUK Detector")
#     app.geometry("400x200")

#     lbl = tk.Label(app, text="Upload Image for TOUK Detection", font=("Arial", 14))
#     lbl.pack(pady=20)

#     upload_btn = tk.Button(app, text="Upload Image", command=detect_image)
#     upload_btn.pack(pady=10)

#     app.mainloop()


# # === Register Window ===
# def open_register_window():
#     global register_window, entry_username, entry_password, entry_phone, entry_email, entry_gender, entry_address
#     register_window = tk.Toplevel()
#     register_window.title("Register")
#     register_window.geometry("400x400")

#     labels = ["Username", "Password", "Phone", "Email", "Gender", "Address"]
#     entries = []

#     for i, label in enumerate(labels):
#         tk.Label(register_window, text=label).grid(row=i, column=0, padx=10, pady=5)
#         entry = tk.Entry(register_window, show="*" if label == "Password" else None)
#         entry.grid(row=i, column=1, padx=10, pady=5)
#         entries.append(entry)

#     entry_username, entry_password, entry_phone, entry_email, entry_gender, entry_address = entries

#     tk.Button(register_window, text="Register", command=register_user).grid(row=6, column=0, columnspan=2, pady=10)


# # === Login Window ===
# login_window = tk.Tk()
# login_window.title("Login")
# login_window.geometry("400x200")

# tk.Label(login_window, text="Username").pack()
# login_username = tk.Entry(login_window)
# login_username.pack()

# tk.Label(login_window, text="Password").pack()
# login_password = tk.Entry(login_window, show="*")
# login_password.pack()

# tk.Button(login_window, text="Login", command=login_user).pack(pady=10)
# tk.Button(login_window, text="Register", command=open_register_window).pack()

# login_window.mainloop()
