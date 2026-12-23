import os
import base64
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load EMNIST Balanced class mapping
# 0-9: '0'-'9' (ASCII 48-57)
# 10-35: 'A'-'Z' (ASCII 65-90)
# 36-46: 'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't' (ASCII 97, 98, 100, 101, 102, 103, 104, 110, 113, 114, 116)
EMNIST_CLASSES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't'
]

# Path to the saved model
MODEL_PATH = r'C:\Users\ACER\OneDrive\Documents\java\.vscode\Neural_Network_project\saved_models\final.keras'
model = None

def get_model():
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            print(f"Loading trained model from {MODEL_PATH}...")
            model = tf.keras.models.load_model(MODEL_PATH)
        else:
            print("Model file not found. Please train the model first by running model_training.py.")
    return model


def preprocess_image(img):
    # 1. Convert image to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 2. Detect background and invert if necessary
    h, w = gray.shape

    border_pixels = np.concatenate([
        gray[0, :],
        gray[-1, :],
        gray[:, 0],
        gray[:, -1]
    ])

    if np.mean(border_pixels) > 127:
        inverted = cv2.bitwise_not(gray)
    else:
        inverted = gray.copy()

    # 3. Detect character boundaries
    _, thresh = cv2.threshold(
        inverted, 30, 255, cv2.THRESH_BINARY
    )

    coords = cv2.findNonZero(thresh)

    if coords is not None:
        x, y, w_box, h_box = cv2.boundingRect(coords)
        cropped = inverted[y:y+h_box, x:x+w_box]

        # 4. Resize while preserving aspect ratio
        scale = 20.0 / max(w_box, h_box)

        new_w = max(1, int(round(w_box * scale)))
        new_h = max(1, int(round(h_box * scale)))

        resized = cv2.resize(
            cropped,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

        # 5. Center character in 28x28 canvas
        canvas = np.zeros((28, 28), dtype=np.uint8)

        x_offset = (28 - new_w) // 2
        y_offset = (28 - new_h) // 2

        canvas[
            y_offset:y_offset+new_h,
            x_offset:x_offset+new_w
        ] = resized

    else:
        canvas = np.zeros((28, 28), dtype=np.uint8)

    # 6. Normalize
    canvas = canvas.astype(np.float32) / 255.0



    # 8. Flatten to 784 pixels
    input_data = canvas.reshape(1, 784)

    return input_data

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/recognition')
def recognition():
    # Warm up model when visiting recognition page
    get_model()
    return render_template('recognition.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def predict():
    trained_model = get_model()
    if trained_model is None:
        return jsonify({
            'success': False, 
            'error': 'Model is not trained yet. Run model_training.py first.'
        }), 500

    try:
        # Retrieve image data from the request
        if 'image' in request.files:
            # File upload
            file = request.files['image']
            img_bytes = file.read()
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif request.is_json and 'image_data' in request.json:
            # Drawing pad base64 data
            base64_data = request.json['image_data']
            if ',' in base64_data:
                base64_data = base64_data.split(',')[1]
            img_bytes = base64.b64decode(base64_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            return jsonify({'success': False, 'error': 'No image data provided'}), 400

        if img is None:
            return jsonify({'success': False, 'error': 'Invalid image format'}), 400

        # Preprocess image
        input_tensor = preprocess_image(img)

        # Make prediction
        predictions = trained_model.predict(input_tensor)
        predicted_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_idx])
        
        predicted_char = EMNIST_CLASSES[predicted_idx]

        # For debug and visualization: return base64 representation of what the network saw
        # This helps in debugging preprocessing issues
        preprocessed_img = (input_tensor[0].reshape(28, 28) * 255).astype(np.uint8)
        _, buffer = cv2.imencode('.png', preprocessed_img)
        seen_base64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            'success': True,
            'character': predicted_char,
            'confidence': confidence,
            'seen_image': f"data:image/png;base64,{seen_base64}"
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    # Initialize the model on startup
    get_model()
    # Run the server
    app.run(host='0.0.0.0', port=5000, debug=True)
