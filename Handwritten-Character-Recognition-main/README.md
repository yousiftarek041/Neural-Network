# ScriptSense AI - Handwritten Character Recognition

ScriptSense AI is a fully functional web application that uses a deep Convolutional Neural Network (CNN) trained on the EMNIST Balanced dataset to recognize handwritten digits and English letters in real-time.

## Project Features
- **Interactive Drawing Pad**: Draw characters directly on the screen with a mouse or touch device.
- **Image File Upload**: Upload scanned images (PNG, JPG, JPEG) of handwritten letters/digits.
- **Advanced Preprocessing (OpenCV)**: Automatically crops character bounding boxes, adjusts aspect-ratio, centers, pads to a 28x28 grid, and inverts background contrast if required to match EMNIST training conditions.
- **Model Insight**: Displays the visual "AI Perspective" (preprocessed image sent to the neural network) alongside the prediction and confidence score.

---

## Technical Stack
- **Backend**: Python, Flask, TensorFlow/Keras, OpenCV-Python, NumPy, EMNIST
- **Frontend**: HTML5 Canvas, Vanilla CSS (Glassmorphic Theme), Vanilla JavaScript (AJAX API integration)

---

## Installation & Setup

1. **Clone or navigate to the project directory**:
   ```bash
   cd "c:\Users\Dhanush kumar\OneDrive\Documents\ca1"
   ```

2. **Activate the virtual environment**:
   - On Windows (PowerShell):
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   - On Windows (Command Prompt):
     ```cmd
     .venv\Scripts\activate.bat
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Training the CNN Model

To train the CNN model on EMNIST Balanced (shuffled subset of 45,120 training samples, 5 epochs, achieving ~87% test accuracy), run:
```bash
python model_training.py
```
*Note: The dataset zip file (approx 535MB) is downloaded and cached automatically on the first run.*

---

## Running the Web Application

To launch the web application server:
```bash
python app.py
```
After the server initializes, open your web browser and visit:
**[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## Model & Preprocessing Summary

### CNN Architecture
- **Input**: 28x28x1 Grayscale normalized image
- **Conv2D Blocks**: Two blocks of double Conv2D (32 and 64 filters) + Batch Normalization + Max Pooling + Dropout.
- **Fully Connected Block**: Dense layer (256 nodes) + Batch Normalization + Dropout.
- **Output Layer**: 47 units with Softmax activation representing Digits (0-9), Uppercase (A-Z), and selected Lowercase letters (`a`, `b`, `d`, `e`, `f`, `g`, `h`, `n`, `q`, `r`, `t`).

### Preprocessing Flow
1. **Grayscale**: Convert BGR to single-channel.
2. **Auto-Invert**: If average border value is > 127 (light background), invert the image to produce a white character on a black canvas.
3. **Crop Bounding Box**: Extract the character footprint.
4. **Scale & Pad**: Resize the cropped character to fit a 20x20 bounding box and center it inside a 28x28 canvas (padding with black).
5. **Normalize**: Divide pixel values by 255.0 to map them between `[0.0, 1.0]`.
