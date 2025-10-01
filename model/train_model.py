import os
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.applications import MobileNetV2 # type: ignore
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D # type: ignore
from tensorflow.keras.models import Model # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore

# Set these paths to your dataset using absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, '../dataset/train')
TEST_DIR = os.path.join(BASE_DIR, '../dataset/test')
MODEL_PATH = os.path.join(BASE_DIR, 'vgg_model.h5')
LABELS_PATH = os.path.join(BASE_DIR, 'labels.txt')



# MobileNetV2 expects 160x160 or 224x224 RGB images (we'll use 160x160 for speed)
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 2  # quick test

# Data generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest')
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_generator.class_indices)
print(f"Classes: {train_generator.class_indices}")
with open(LABELS_PATH, 'w') as f:
    for label in train_generator.class_indices:
        f.write(label + '\n')


# Build MobileNetV2-based model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer=Adam(learning_rate=1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print(model.summary())

# Train
model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator
)

# Save model
model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")