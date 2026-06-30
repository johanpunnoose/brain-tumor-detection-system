# ==========================================================
# Brain Tumor Detection System (Professional Version)
# Developed By : Jesuraj R
# Version : 4.0
# ==========================================================

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk

import tensorflow as tf
import numpy as np

from datetime import datetime

import os
import shutil


# ==========================================================
# LOAD CNN MODEL
# ==========================================================

model = tf.keras.models.load_model("brain_tumor_cnn.h5")

classes = [
    "Glioma Tumor",
    "Meningioma Tumor",
    "No Tumor",
    "Pituitary Tumor"
]

file_path = ""


# ==========================================================
# MAIN WINDOW
# ==========================================================

root = tk.Tk()

root.title("Brain Tumor Detection System")

root.geometry("1450x850")

root.configure(bg="#EDF4FA")

root.resizable(False, False)


# ==========================================================
# HEADER
# ==========================================================

header = tk.Frame(
    root,
    bg="#0B3C5D",
    height=90
)

header.pack(fill="x")

header.pack_propagate(False)


# ==========================================================
# HOSPITAL LOGO
# ==========================================================

logo = Image.open("logo.png")

logo = logo.resize((75,75), Image.Resampling.LANCZOS)

logo_photo = ImageTk.PhotoImage(logo)

logo_label = tk.Label(
    header,
    image=logo_photo,
    bg="#0B3C5D"
)

logo_label.image = logo_photo

logo_label.place(x=20,y=7)


# ==========================================================
# TITLE
# ==========================================================

title = tk.Label(
    header,
    text="BRAIN TUMOR DETECTION SYSTEM",
    font=("Segoe UI",24,"bold"),
    bg="#0B3C5D",
    fg="white"
)

title.place(x=120,y=15)


subtitle = tk.Label(
    header,
    text="AI Powered MRI Analysis using Convolutional Neural Network",
    font=("Segoe UI",11),
    bg="#0B3C5D",
    fg="white"
)

subtitle.place(x=123,y=55)


# ==========================================================
# DATE & TIME
# ==========================================================

time_label = tk.Label(
    header,
    font=("Segoe UI",12,"bold"),
    bg="#0B3C5D",
    fg="white"
)

time_label.place(x=1160,y=30)


def update_time():

    current = datetime.now().strftime("%d-%m-%Y   %I:%M:%S %p")

    time_label.config(text=current)

    root.after(1000,update_time)


update_time()


# ==========================================================
# MAIN CONTAINER
# ==========================================================

main = tk.Frame(
    root,
    bg="#EDF4FA"
)

main.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=20
)


# ==========================================================
# LEFT PANEL
# ==========================================================

left = tk.Frame(
    main,
    bg="white",
    bd=2,
    relief="ridge",
    width=450
)

left.pack(
    side="left",
    fill="y",
    padx=(0,15)
)

left.pack_propagate(False)


# ==========================================================
# MRI TITLE  (packed top -> reserves its space first)
# ==========================================================

tk.Label(
    left,
    text="MRI SCAN IMAGE",
    font=("Segoe UI",20,"bold"),
    bg="white",
    fg="#0B3C5D"
).pack(side="top", pady=15)


# ==========================================================
# BUTTON PANEL
# Packed SECOND (side="bottom") so its space is reserved
# before the image is given the leftover area.
# Functions are defined further below, but the buttons can
# still be created now and wired to them afterwards because
# Python only needs the function names to exist by the time
# the GUI mainloop actually runs / the button is clicked -
# so we just need the command functions defined before
# root.mainloop() is called at the very end of the file.
# ==========================================================

button_frame = tk.Frame(
    left,
    bg="white"
)

button_frame.pack(
    side="bottom",
    pady=10
)


# ==========================================================
# MRI INFORMATION BOX
# Packed THIRD (side="bottom") - sits just above the buttons
# ==========================================================

info_frame = tk.LabelFrame(
    left,
    text="MRI Information",
    font=("Segoe UI",11,"bold"),
    bg="white"
)

info_frame.pack(
    side="bottom",
    fill="x",
    padx=20,
    pady=10
)

image_info = tk.Label(
    info_frame,
    text="""
File Name : -

Resolution : -

Format : -

Status : Waiting for MRI
""",
    justify="left",
    font=("Segoe UI",11),
    bg="white"
)

image_info.pack(
    anchor="w",
    padx=15,
    pady=10
)


# ==========================================================
# IMAGE FRAME
# Packed LAST -> takes whatever vertical space is left
# between the title (top) and info+buttons (bottom)
# ==========================================================

image_frame = tk.Frame(
    left,
    width=300,
    height=280,
    bg="#F8FAFC",
    relief="solid",
    bd=2
)

image_frame.pack(side="top", expand=True)

image_frame.pack_propagate(False)


image_label = tk.Label(
    image_frame,
    bg="#F5F8FC"
)

image_label.pack(
    expand=True,
    padx=5,
    pady=5
)


# ==========================================================
# RIGHT PANEL
# ==========================================================

right = tk.Frame(
    main,
    bg="white",
    bd=2,
    relief="ridge"
)

right.pack(
    side="right",
    fill="both",
    expand=True
)


# ==========================================================
# PATIENT DETAILS
# ==========================================================

patient_frame = tk.LabelFrame(
    right,
    text="Patient Details",
    font=("Segoe UI",12,"bold"),
    bg="white",
    fg="#0B3C5D"
)

patient_frame.pack(
    fill="x",
    padx=20,
    pady=15
)


# --------------------------
# Patient Name
# --------------------------

tk.Label(
    patient_frame,
    text="Patient Name",
    font=("Segoe UI",11),
    bg="white"
).grid(row=0,column=0,padx=15,pady=10,sticky="w")

patient_name = tk.Entry(
    patient_frame,
    width=30,
    font=("Segoe UI",11)
)

patient_name.grid(row=0,column=1,padx=10)


# --------------------------
# Patient ID
# --------------------------

tk.Label(
    patient_frame,
    text="Patient ID",
    font=("Segoe UI",11),
    bg="white"
).grid(row=0,column=2,padx=15,pady=10,sticky="w")

patient_id = tk.Entry(
    patient_frame,
    width=25,
    font=("Segoe UI",11)
)

patient_id.grid(row=0,column=3,padx=10)


# --------------------------
# Age
# --------------------------

tk.Label(
    patient_frame,
    text="Age",
    font=("Segoe UI",11),
    bg="white"
).grid(row=1,column=0,padx=15,pady=10,sticky="w")

patient_age = tk.Entry(
    patient_frame,
    width=30,
    font=("Segoe UI",11)
)

patient_age.grid(row=1,column=1,padx=10)


# --------------------------
# Gender
# --------------------------

tk.Label(
    patient_frame,
    text="Gender",
    font=("Segoe UI",11),
    bg="white"
).grid(row=1,column=2,padx=15,pady=10,sticky="w")

gender_box = ttk.Combobox(
    patient_frame,
    values=["Male","Female","Other"],
    width=22,
    state="readonly",
    font=("Segoe UI",10)
)

gender_box.grid(row=1,column=3,padx=10)

gender_box.current(0)


# ==========================================================
# PREDICTION RESULT
# ==========================================================

prediction_frame = tk.LabelFrame(
    right,
    text="Prediction Result",
    font=("Segoe UI",12,"bold"),
    bg="white",
    fg="#0B3C5D"
)

prediction_frame.pack(
    fill="x",
    padx=20,
    pady=10
)


# ==========================================================
# Tumor Type
# ==========================================================

tk.Label(
    prediction_frame,
    text="Tumor Type",
    font=("Segoe UI",12,"bold"),
    bg="white"
).grid(row=0,column=0,padx=20,pady=12,sticky="w")


tumor_result = tk.Label(
    prediction_frame,
    text="Waiting...",
    font=("Segoe UI",12,"bold"),
    fg="blue",
    bg="white"
)

tumor_result.grid(row=0,column=1,sticky="w")


# ==========================================================
# Confidence
# ==========================================================

tk.Label(
    prediction_frame,
    text="Confidence",
    font=("Segoe UI",12,"bold"),
    bg="white"
).grid(row=1,column=0,padx=20,pady=10,sticky="w")


confidence_bar = ttk.Progressbar(
    prediction_frame,
    orient="horizontal",
    length=300,
    mode="determinate"
)

confidence_bar.grid(
    row=1,
    column=1,
    padx=10
)


confidence_label = tk.Label(
    prediction_frame,
    text="0 %",
    font=("Segoe UI",11),
    bg="white"
)

confidence_label.grid(
    row=1,
    column=2,
    padx=10
)


# ==========================================================
# Risk Level
# ==========================================================

tk.Label(
    prediction_frame,
    text="Risk Level",
    font=("Segoe UI",12,"bold"),
    bg="white"
).grid(row=2,column=0,padx=20,pady=10,sticky="w")


risk_label = tk.Label(
    prediction_frame,
    text="Waiting...",
    font=("Segoe UI",12,"bold"),
    fg="blue",
    bg="white"
)

risk_label.grid(row=2,column=1,sticky="w")


# ==========================================================
# Detection Status
# ==========================================================

tk.Label(
    prediction_frame,
    text="Status",
    font=("Segoe UI",12,"bold"),
    bg="white"
).grid(row=3,column=0,padx=20,pady=10,sticky="w")


status_label = tk.Label(
    prediction_frame,
    text="Ready",
    font=("Segoe UI",12,"bold"),
    fg="green",
    bg="white"
)

status_label.grid(row=3,column=1,sticky="w")


# ==========================================================
# RECOMMENDATION
# ==========================================================

recommendation_frame = tk.LabelFrame(
    right,
    text="Recommendation",
    font=("Segoe UI",12,"bold"),
    bg="white",
    fg="#0B3C5D"
)

recommendation_frame.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=15
)


recommendation_label = tk.Label(
    recommendation_frame,
    text="Upload an MRI image and click Detect Tumor.",
    justify="left",
    wraplength=600,
    bg="white",
    font=("Segoe UI",11)
)

recommendation_label.pack(
    anchor="nw",
    padx=20,
    pady=20
)


# ==========================================================
# UPLOAD MRI IMAGE
# ==========================================================

def upload_image():

    global file_path

    file_path = filedialog.askopenfilename(

        title="Select MRI Image",

        filetypes=[
            ("Image Files","*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if file_path == "":
        return


    # ------------------------------------------
    # Read Image
    # ------------------------------------------

    img = Image.open(file_path).convert("RGB")


    # Save original image information

    file_name = os.path.basename(file_path)

    width, height = img.size

    image_format = img.format

    if image_format is None:
        image_format = file_name.split(".")[-1].upper()


    # ------------------------------------------
    # Resize Without Distortion
    # ------------------------------------------

    display_img = img.copy()

# ---- Center-crop to a square first ----
    w, h = display_img.size
    min_side = min(w, h)
    left_crop = (w - min_side) // 2
    top_crop = (h - min_side) // 2
    display_img = display_img.crop((
        left_crop,
        top_crop,
        left_crop + min_side,
        top_crop + min_side
    ))

    # ---- Now resize the square crop to fill the frame ----
    display_img = display_img.resize((280, 280), Image.Resampling.LANCZOS)

    photo = ImageTk.PhotoImage(display_img)

    image_label.config(image=photo)

    image_label.image = photo


    # ------------------------------------------
    # Show Image Information
    # ------------------------------------------

    image_info.config(

        text=f"""

File Name : {file_name}

Resolution : {width} × {height}

Format : {image_format}

Status : Image Loaded Successfully

"""
    )


    # ------------------------------------------
    # Reset Previous Prediction
    # ------------------------------------------

    tumor_result.config(

        text="Waiting...",
        fg="blue"
    )

    confidence_bar["value"] = 0

    confidence_label.config(text="0 %")

    risk_label.config(

        text="Waiting...",
        fg="blue"
    )

    status_label.config(

        text="Image Loaded",
        fg="#1565C0"
    )

    recommendation_label.config(

        text="""
MRI image uploaded successfully.

Click 'Detect Tumor'
to start AI analysis.
"""
    )


# ==========================================================
# DETECT TUMOR
# ==========================================================

def detect_tumor():

    global file_path

    if file_path == "":
        messagebox.showwarning(
            "Warning",
            "Please upload an MRI image first."
        )
        return

    # Check patient details

    if patient_name.get().strip() == "" or patient_id.get().strip() == "":

        messagebox.showwarning(
            "Missing Details",
            "Please enter Patient Name and Patient ID."
        )

        return


    # -----------------------------------------
    # Status
    # -----------------------------------------

    status_label.config(
        text="Analyzing MRI...",
        fg="#FF9800"
    )

    root.update()


    # -----------------------------------------
    # Read Image
    # -----------------------------------------

    img = Image.open(file_path).convert("RGB")

    img = img.resize((128,128))

    img = np.array(img)

    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=0)


    # -----------------------------------------
    # CNN Prediction
    # -----------------------------------------

    prediction = model.predict(img, verbose=0)

    index = np.argmax(prediction)

    confidence = float(np.max(prediction) * 100)

    tumor = classes[index]


    # -----------------------------------------
    # Confidence
    # -----------------------------------------

    confidence_bar["value"] = confidence

    confidence_label.config(
        text=f"{confidence:.2f} %"
    )


    # -----------------------------------------
    # Risk Level
    # -----------------------------------------

    if tumor == "No Tumor":

        risk = "None"

        risk_color = "green"

    else:

        if confidence >= 95:

            risk = "High"

            risk_color = "red"

        elif confidence >= 80:

            risk = "Moderate"

            risk_color = "#FF9800"

        else:

            risk = "Low"

            risk_color = "#1565C0"


    risk_label.config(

        text=risk,

        fg=risk_color
    )


    # -----------------------------------------
    # Tumor Type
    # -----------------------------------------

    if tumor == "No Tumor":

        tumor_result.config(
            text=tumor,
            fg="green"
        )

        recommendation = """
✅ No Brain Tumor Detected

• MRI appears normal.

• Continue routine health checkups.

• Maintain a healthy lifestyle.

• Consult a doctor if symptoms continue.
"""

    elif tumor == "Glioma Tumor":

        tumor_result.config(
            text=tumor,
            fg="red"
        )

        recommendation = """
⚠ Glioma Tumor Detected

• Consult a Neurosurgeon.

• MRI with contrast is recommended.

• Additional clinical evaluation required.

• Treatment may include surgery,
  radiation therapy or chemotherapy.
"""

    elif tumor == "Meningioma Tumor":

        tumor_result.config(
            text=tumor,
            fg="#F57C00"
        )

        recommendation = """
⚠ Meningioma Tumor Detected

• Consult a Neurologist.

• Usually slow growing.

• Periodic MRI follow-up advised.

• Surgery may be required if necessary.
"""

    else:

        tumor_result.config(
            text=tumor,
            fg="purple"
        )

        recommendation = """
⚠ Pituitary Tumor Detected

• Consult an Endocrinologist.

• Hormone evaluation recommended.

• Vision examination advised.

• MRI follow-up required.
"""


    recommendation_label.config(
        text=recommendation
    )


    # -----------------------------------------
    # Detection Complete
    # -----------------------------------------

    status_label.config(
        text="Detection Completed",
        fg="green"
    )


# ==========================================================
# CLEAR FUNCTION
# ==========================================================

def clear_all():

    global file_path

    file_path = ""

    image_label.config(image="")
    image_label.image = None

    image_info.config(text="""
File Name : -

Resolution : -

Format : -

Status : Waiting for MRI
""")

    patient_name.delete(0, tk.END)
    patient_id.delete(0, tk.END)

    tumor_result.config(
        text="Waiting...",
        fg="blue"
    )

    confidence_bar["value"] = 0

    confidence_label.config(text="0 %")

    risk_label.config(
        text="Waiting...",
        fg="blue"
    )

    status_label.config(
        text="Ready",
        fg="green"
    )

    recommendation_label.config(
        text="Upload an MRI image and click Detect Tumor."
    )


# ==========================================================
# SAVE REPORT
# ==========================================================

def save_report():

    global file_path

    if patient_name.get().strip() == "" or patient_id.get().strip() == "":

        messagebox.showwarning(
            "Missing Details",
            "Please enter Patient Name and Patient ID."
        )

        return

    if file_path == "":

        messagebox.showwarning(
            "Missing MRI",
            "Please upload an MRI image."
        )

        return


    patient_folder = os.path.join(
        "Patients",
        f"{patient_name.get().strip()}_{patient_id.get().strip()}"
    )

    os.makedirs(patient_folder, exist_ok=True)


    # -----------------------------------------
    # Copy MRI Image
    # -----------------------------------------

    extension = os.path.splitext(file_path)[1]

    shutil.copy(
        file_path,
        os.path.join(patient_folder, "MRI_Image" + extension)
    )


    # -----------------------------------------
    # Save Report
    # -----------------------------------------

    report_path = os.path.join(
        patient_folder,
        "Report.txt"
    )

    report = f"""
======================================================
        BRAIN TUMOR DETECTION REPORT
======================================================

Date :
{datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")}

Patient Name :
{patient_name.get()}

Patient ID :
{patient_id.get()}

Tumor Type :
{tumor_result.cget("text")}

Confidence :
{confidence_label.cget("text")}

Risk Level :
{risk_label.cget("text")}

Recommendation :

{recommendation_label.cget("text")}

------------------------------------------------------

This result is generated using an AI model.

Clinical confirmation by a qualified doctor is
recommended before making medical decisions.

------------------------------------------------------

Developed By

Jesuraj R
B.E. CSE (AI & ML)

======================================================
"""

    with open(report_path, "w", encoding="utf-8") as file:

        file.write(report)


    messagebox.showinfo(
        "Success",
        f"Patient report saved successfully.\n\n{patient_folder}"
    )


# ==========================================================
# WIRE UP THE BUTTONS
# (button_frame was created earlier, right after "left" was
#  set up, so the buttons reserve their space at the bottom
#  of the left panel before the image area expands)
# ==========================================================

# ------------------------------
# Upload Button
# ------------------------------

upload_btn = tk.Button(

    button_frame,

    text="📂 Upload MRI",

    font=("Segoe UI",12,"bold"),

    bg="#2E7D32",

    fg="white",

    width=18,

    cursor="hand2",

    command=upload_image
)

upload_btn.grid(
    row=0,
    column=0,
    padx=8,
    pady=8
)


# ------------------------------
# Detect Button
# ------------------------------

detect_btn = tk.Button(

    button_frame,

    text="🔍 Detect Tumor",

    font=("Segoe UI",12,"bold"),

    bg="#1565C0",

    fg="white",

    width=18,

    cursor="hand2",

    command=detect_tumor
)

detect_btn.grid(
    row=1,
    column=0,
    padx=8,
    pady=8
)


# ------------------------------
# Save Button
# ------------------------------

save_btn = tk.Button(

    button_frame,

    text="💾 Save Report",

    font=("Segoe UI",12,"bold"),

    bg="#6A1B9A",

    fg="white",

    width=18,

    cursor="hand2",

    command=save_report
)

save_btn.grid(
    row=2,
    column=0,
    padx=8,
    pady=8
)


# ------------------------------
# Clear Button
# ------------------------------

clear_btn = tk.Button(

    button_frame,

    text="🗑 Clear",

    font=("Segoe UI",12,"bold"),

    bg="#C62828",

    fg="white",

    width=18,

    cursor="hand2",

    command=clear_all
)

clear_btn.grid(
    row=3,
    column=0,
    padx=8,
    pady=8
)


# ==========================================================
# RUN THE APPLICATION
# ==========================================================

root.mainloop()
