# =============================================================================
# PROJECT: MEDICAL X-RAY ANALYSIS SYSTEM (Doctor-Friendly GUI Version)
# COURSE CODE: BCM2013 (Digital Image Processing)
# TOPIC: Medical Image Analysis (Classification & Enhancement)
# =============================================================================

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==========================================
# MODULE 1: IMAGE ENHANCEMENT
# ==========================================
def apply_enhancement(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(img)
    blurred = cv2.GaussianBlur(enhanced, (5,5), 0)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
    return sharpened

# ==========================================
# MODULE 2: COLOUR IMAGE PROCESSING
# ==========================================
def apply_pseudo_colour(img):
    colored_img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
    return cv2.cvtColor(colored_img, cv2.COLOR_BGR2RGB)

# ==========================================
# MODULE 3: IMAGE SEGMENTATION
# ==========================================
def segment_regions(img):
    return cv2.Canny(img, 50, 150)

# ==========================================
# MODULE 4: FEATURE EXTRACTION
# ==========================================
def extract_glcm_features(img):
    glcm = graycomatrix(img, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    features = {
        "contrast": graycoprops(glcm, 'contrast')[0, 0],
        "energy": graycoprops(glcm, 'energy')[0, 0],
        "homogeneity": graycoprops(glcm, 'homogeneity')[0, 0]
    }
    return features

# ==========================================
# MODULE 5: CLASSIFICATION
# ==========================================
def classify_condition(features):
    contrast = features["contrast"]
    if contrast > 40.0:
        return "ABNORMAL DETECTED", "High local contrast detected (Potential Fracture)"
    else:
        return "NORMAL", "Texture is uniform (Healthy Bone Structure)"

# ==========================================
# MODULE 6: QUALITY METRICS
# ==========================================
def calculate_mse(original, processed):
    err = np.mean((original.astype("float") - processed.astype("float")) ** 2)
    return err

def calculate_psnr(original, processed):
    mse = calculate_mse(original, processed)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 10 * np.log10((max_pixel ** 2) / mse)
    return psnr

# ==========================================
# PIPELINE EXECUTION
# ==========================================
diagnosis_counts = {"NORMAL": 0, "ABNORMAL DETECTED": 0}

def process_image(file_path):
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        info_text.set("Error: Could not read image.")
        return

    # Step 1: Enhancement
    enhanced = apply_enhancement(img)

    # Step 2: Colour Processing
    pseudo = apply_pseudo_colour(enhanced)

    # Step 3: Segmentation
    segmented = segment_regions(enhanced)

    # Step 4: Feature Extraction
    feats = extract_glcm_features(enhanced)

    # Step 5: Classification
    diagnosis, details = classify_condition(feats)

    # Step 6: Quality Metrics
    mse_value = calculate_mse(img, enhanced)
    psnr_value = calculate_psnr(img, enhanced)

    # Sigmoid confidence scaling
    confidence = 100 / (1 + np.exp(-(feats['contrast'] - 40) / 10))

    # Update diagnosis counts
    diagnosis_counts[diagnosis] += 1

    # Convert images to Tkinter format
    def to_tk(image, mode="L"):
        if mode == "L":
            return ImageTk.PhotoImage(Image.fromarray(image).resize((200,200)))
        else:
            return ImageTk.PhotoImage(Image.fromarray(image).resize((200,200)))

    orig_tk = to_tk(img)
    enh_tk = to_tk(enhanced)
    seg_tk = to_tk(segmented)
    pseudo_tk = to_tk(pseudo, mode="RGB")

    # Update GUI image labels
    original_label.config(image=orig_tk); original_label.image = orig_tk
    enhanced_label.config(image=enh_tk); enhanced_label.image = enh_tk
    seg_label.config(image=seg_tk); seg_label.image = seg_tk
    pseudo_label.config(image=pseudo_tk); pseudo_label.image = pseudo_tk

    # Update info text (doctor-friendly)
    info_text.set(
        f"Diagnostic Report:\n"
        f"Diagnosis: {diagnosis}\n"
        f"Details: {details}\n\n"
        f"Confidence Score: {confidence:.1f}%\n"
        f"Contrast Value: {feats['contrast']:.2f} (Threshold = 40.0)\n"
        f"MSE: {mse_value:.2f} | PSNR: {psnr_value:.2f} dB\n"
    )

    # Update bar chart
    update_chart()

# ==========================================
# GUI FUNCTIONS
# ==========================================
def upload_image():
    file_path = filedialog.askopenfilename(
        title="Select X-Ray Image",
        filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp;*.tif")]
    )
    if file_path:
        process_image(file_path)

def update_chart():
    # Clear previous chart
    for widget in chart_frame.winfo_children():
        widget.destroy()

    # Create bar chart
    fig, ax = plt.subplots(figsize=(4,3))
    categories = list(diagnosis_counts.keys())
    values = list(diagnosis_counts.values())
    ax.bar(categories, values, color=['green','red'])
    ax.set_title("Classification Results")
    ax.set_ylabel("Number of Cases")

    # Embed chart in Tkinter
    canvas = FigureCanvasTkAgg(fig, master=chart_frame)
    canvas.draw()
    canvas.get_tk_widget().pack()

# ==========================================
# MAIN GUI
# ==========================================
root = tk.Tk()
root.title("Medical X-Ray Analysis System")
root.geometry("950x700")

# Frame for images
frame = tk.Frame(root)
frame.pack()

# Image placeholders
original_label = tk.Label(frame)
original_label.grid(row=0, column=0, padx=10)
enhanced_label = tk.Label(frame)
enhanced_label.grid(row=0, column=1, padx=10)
seg_label = tk.Label(frame)
seg_label.grid(row=0, column=2, padx=10)
pseudo_label = tk.Label(frame)
pseudo_label.grid(row=0, column=3, padx=10)

# Captions under each image
tk.Label(frame, text="Original").grid(row=1, column=0)
tk.Label(frame, text="Enhanced").grid(row=1, column=1)
tk.Label(frame, text="Segmentation").grid(row=1, column=2)
tk.Label(frame, text="Pseudo-Colour").grid(row=1, column=3)

# Upload button
upload_btn = ttk.Button(root, text="📂 Upload X-ray Image", command=upload_image)
upload_btn.pack(pady=10)

# Info text under images
info_text = tk.StringVar()
info_label = tk.Label(root, textvariable=info_text, font=("Segoe UI", 11), justify="left", wraplength=850)
info_label.pack(pady=20)

# Chart frame
chart_frame = tk.Frame(root)
chart_frame.pack(pady=10)

# Run GUI loop
root.mainloop()
