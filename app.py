import os
from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import cv2
import numpy as np
import tensorflow as tf

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app = Flask(__name__)
print("[DEBUG] Flask template_folder:", app.template_folder)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load Keras model and labels
MODEL_PATH = 'model/vgg_model.h5'
LABELS_PATH = 'model/labels.txt'
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, 'r') as f:
    labels = [line.strip() for line in f]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(filepath):
    # Read as RGB
    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (160, 160))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)  # shape (1, 160, 160, 3)
    return img

@app.route('/', methods=['GET', 'POST'])
@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    print("[DEBUG] upload_file route called, method:", request.method)
    if request.method == 'POST':
        print('[DEBUG] POST handler entered')
        if 'file' not in request.files:
            print('[DEBUG] No file part in request.files')
            return render_template('upload2.html', error='No file part')
        file = request.files['file']
        print(f'[DEBUG] file.filename: {file.filename}')
        if file.filename == '':
            print('[DEBUG] No selected file')
            return render_template('upload2.html', error='No selected file')
        if file and allowed_file(file.filename):
            print('[DEBUG] File is allowed')
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            print(f"[DEBUG] File saved to {filepath}")
            # Predict
            try:
                img = preprocess_image(filepath)
                print(f"[DEBUG] Image preprocessed, shape: {img.shape}")
                preds = model.predict(img)
                print(f"[DEBUG] Prediction done, preds: {preds}")
                pred_idx = np.argmax(preds[0])
                pred_label = labels[pred_idx]
                print(f"[DEBUG] Predicted label: {pred_label}")
                return render_template('result2.html', filename=filename, character=pred_label)
            except Exception as e:
                print(f"[DEBUG] Exception in prediction or rendering: {e}")
                return f"DEBUG: Exception in prediction or rendering: {e}"
        else:
            print('[DEBUG] File not allowed or missing')
            return render_template('upload2.html', error='Invalid file type')
    try:
        return render_template('upload2.html')
    except Exception as e:
        return f"DEBUG: Template render error: {e}"

@app.route('/predict', methods=['POST'])
def predict_api():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file and allowed_file(file.filename):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
        file.save(filepath)
    img = preprocess_image(filepath)
    preds = model.predict(img)
    pred_idx = np.argmax(preds[0])
    pred_label = labels[pred_idx]
    return jsonify({'character': pred_label})
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)