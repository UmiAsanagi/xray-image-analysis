# Medical X-ray Image Analysis

A Python desktop application that enhances X-ray images and flags possible fractures, using a classic digital image processing pipeline (no deep learning).

![Original, enhanced, segmented and pseudo-coloured X-ray](screenshots/gui-output.jpg)

## Problem

Raw X-ray images often have low contrast and noise, which can hide fine bone detail. This tool makes anatomical structures easier to see and highlights images that may need a closer look.

## Pipeline

![Workflow](screenshots/workflow.jpg)

1. **Enhancement:** CLAHE for local contrast, then unsharp masking (Gaussian blur + weighted add) to sharpen edges.
2. **Colour processing:** JET pseudo-colour map so dense bone and soft tissue are easier to tell apart.
3. **Segmentation:** Canny edge detection outlines bone shapes and cracks.
4. **Feature extraction:** GLCM texture features: contrast, energy and homogeneity.
5. **Classification:** rule-based. A GLCM contrast above 40 is flagged **ABNORMAL** (potential fracture), otherwise **NORMAL**.
6. **Quality metrics:** MSE and PSNR between the original and the enhanced image.

The GUI shows all four image stages side by side, a diagnostic report with a confidence score, and a bar chart of results across the images you load.

## Example result

![Diagnostic report panel](screenshots/report-panel.png)

On a sample fractured X-ray: **MSE 717.44**, **PSNR 19.57 dB**, GLCM contrast **72.18**, giving **ABNORMAL DETECTED**.

## Run it

```bash
pip install -r requirements.txt
python xray_analysis.py
```

Click **Upload X-ray Image** and choose a `.jpg`, `.png`, `.bmp` or `.tif` file.

## Tech

- Python
- OpenCV
- scikit-image
- NumPy
- Tkinter
- Matplotlib
- Pillow

## Limitations

- The classifier is a single fixed contrast threshold, not a trained model, so it is sensitive to noise and lighting and has not been validated for accuracy.
- This is a course project for learning purposes and is **not** a medical diagnostic tool.

## Credits

Group project (4 members) for Digital Image Processing (BCM2013), Universiti Malaysia Pahang Al-Sultan Abdullah.
