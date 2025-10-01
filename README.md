# Hand Sign to Text (Flask + OpenCV)

## Setup
# Hand Sign to Text (Flask + Keras + MobileNetV2)

This project is a web app for recognizing hand sign images (e.g., ASL alphabets) using a deep learning model (MobileNetV2, transfer learning) in Flask.

## Features
- Upload a hand sign image and get the predicted character.
- Beautiful Bootstrap UI for upload and result pages.
- Uses a Keras MobileNetV2 model trained on your dataset.
- REST API endpoint for programmatic prediction.

## Setup

1. **Install dependencies:**
	```
	pip install -r requirements.txt
	```

2. **Train the model:**
	```
	python model/train_model.py
	```
	This will create `model/vgg_model.h5` and `model/labels.txt`.

3. **Run the app:**
	```
	python app.py
	```

4. **Visit the app:**
	- [http://127.0.0.1:5000/](http://127.0.0.1:5000/)

## API

- `POST /predict` with form-data `file`: returns JSON with recognized character.

## Project Structure

```
sign_language_project/
├── app.py
├── requirements.txt
├── model/
│   ├── train_model.py
│   ├── vgg_model.h5
│   └── labels.txt
├── templates/
│   ├── upload2.html
│   └── result2.html
├── static/uploads/
└── dataset/
	 ├── train/
	 └── test/
```

## Notes
- Make sure your dataset is organized as subfolders per class in `dataset/train` and `dataset/test`.
- The app expects images to be RGB and will resize them to 160x160 for MobileNetV2.
- If you change the model filename, update `MODEL_PATH` in `app.py` accordingly.