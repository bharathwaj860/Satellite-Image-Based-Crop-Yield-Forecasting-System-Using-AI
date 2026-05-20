import customtkinter as ctk
import tkinter.messagebox as messagebox
import sqlite3
from tkinter import filedialog
import cv2
import numpy as np
from roboflow import Roboflow
from PIL import Image, ImageTk

# Roboflow Init
#pip install supervision==0.25.1 Roboflow==1.1.61  numpy==1.22.0  pillow==9.5.0 opencv-python==4.10.0.84 matplotlib==3.7.5
rf = Roboflow(api_key="cto2SFwA0t7Z5g5qqOQi")
project = rf.workspace().project("satellite-crops-vv6cg-n8ilt")
model = project.version(1).model

# DB Setup
conn = sqlite3.connect("users.db")
cursor = conn.cursor()
cursor.execute('''CREATE TABLE IF NOT EXISTS users (
    username TEXT,
    password TEXT,
    phone TEXT,
    email TEXT,
    gender TEXT,
    address TEXT
)''')
conn.commit()

# App Window
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
app = ctk.CTk()
app.geometry("800x600")
app.title("Logo Detection")

# Background
app.configure(bg="#121212")

# Frames
frame = ctk.CTkFrame(master=app, corner_radius=10)
frame.pack(pady=40, padx=20, fill="both", expand=True)

# Navigation
current_user = None

def register_user():
    def save():
        data = (entry_username.get(), entry_password.get(), entry_phone.get(), entry_email.get(), combo_gender.get(), entry_address.get())
        cursor.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)", data)
        conn.commit()
        messagebox.showinfo("Success", "User registered successfully")
        show_login()

    clear_frame()
    ctk.CTkLabel(frame, text="Register", font=("Arial", 24)).pack(pady=10)
    
    entry_username = ctk.CTkEntry(frame, placeholder_text="Username")
    entry_username.pack(pady=5)
    entry_password = ctk.CTkEntry(frame, placeholder_text="Password", show="*")
    entry_password.pack(pady=5)
    entry_phone = ctk.CTkEntry(frame, placeholder_text="Phone")
    entry_phone.pack(pady=5)
    entry_email = ctk.CTkEntry(frame, placeholder_text="Email")
    entry_email.pack(pady=5)
    combo_gender = ctk.CTkComboBox(frame, values=["Male", "Female", "Other"])
    combo_gender.pack(pady=5)
    entry_address = ctk.CTkEntry(frame, placeholder_text="Address")
    entry_address.pack(pady=5)
    
    ctk.CTkButton(frame, text="Register", command=save).pack(pady=10)
    ctk.CTkButton(frame, text="Go to Login", command=show_login).pack()

def login_user():
    username = entry_username.get()
    password = entry_password.get()
    cursor.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    if cursor.fetchone():
        global current_user
        current_user = username
        show_home()
    else:
        messagebox.showerror("Error", "Invalid credentials")

def show_login():
    clear_frame()
    ctk.CTkLabel(frame, text="Login", font=("Arial", 24)).pack(pady=10)
    
    global entry_username, entry_password
    entry_username = ctk.CTkEntry(frame, placeholder_text="Username")
    entry_username.pack(pady=5)
    entry_password = ctk.CTkEntry(frame, placeholder_text="Password", show="*")
    entry_password.pack(pady=5)
    
    ctk.CTkButton(frame, text="Login", command=login_user).pack(pady=10)
    ctk.CTkButton(frame, text="Go to Register", command=register_user).pack()

def show_home():
    def upload_image():
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if file_path:
            try:
                result = model.predict(file_path, confidence=40).json()
                predictions = result["predictions"]
                image = cv2.imread(file_path)

                for pred in predictions:
                    points = pred["points"]
                    label = f"{pred['class']} {int(pred['confidence'] * 100)}%"
                    polygon = np.array([[int(p["x"]), int(p["y"])] for p in points], np.int32)
                    polygon = polygon.reshape((-1, 1, 2))
                    overlay = image.copy()
                    cv2.fillPoly(overlay, [polygon], color=(0, 255, 255))
                    image = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)
                    M = cv2.moments(polygon)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        cv2.putText(image, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                output_path = "masked_output.jpg"
                cv2.imwrite(output_path, image)

                img = Image.open(output_path)
                img = img.resize((600, 600))
                img = ImageTk.PhotoImage(img)

                img_label.configure(image=img)
                img_label.image = img
                messagebox.showinfo("Done", "Detection completed")
            except Exception as e:
                messagebox.showerror("Error", f"Detection failed: {str(e)}")

    clear_frame()
    ctk.CTkLabel(frame, text=f"Welcome, {current_user}", font=("Arial", 20)).pack(pady=10)
    ctk.CTkButton(frame, text="Upload Image", command=upload_image).pack(pady=10)
    global img_label
    img_label = ctk.CTkLabel(frame, text="")
    img_label.pack()

def clear_frame():
    for widget in frame.winfo_children():
        widget.destroy()

show_login()
app.mainloop()