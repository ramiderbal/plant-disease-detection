import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import os
import json

# Paths
DATA_DIR = "data"   # Updated: point to data directory with all disease class folders
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Data preprocessing + augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,   # 20% data for validation
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

# Get only the disease class folders (exclude PlantVillage subfolder)
import glob
disease_classes = [d for d in os.listdir(DATA_DIR) 
                  if os.path.isdir(os.path.join(DATA_DIR, d)) 
                  and not d.startswith('.') 
                  and d != 'PlantVillage']

print(f"Found {len(disease_classes)} disease classes:")
for i, class_name in enumerate(sorted(disease_classes)):
    print(f"  {i+1}: {class_name}")

# Training set
train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    classes=disease_classes  # Only use the disease class folders
)

# Validation set
val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    classes=disease_classes  # Only use the disease class folders
)

# Print dataset info
print(f"Found {train_generator.samples} training images")
print(f"Found {val_generator.samples} validation images")
print(f"Number of classes: {train_generator.num_classes}")
print(f"Class names: {list(train_generator.class_indices.keys())}")

# Load pre-trained base model
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # freeze base

# Build classifier
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(train_generator.num_classes, activation="softmax")
])

# Compile model
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# Print model summary
model.summary()

# Add callbacks for better training
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/best_model.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        verbose=1
    )
]

# Train
print("Starting training...")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20,  # Increased epochs with early stopping
    callbacks=callbacks
)

# Save final model
os.makedirs("models", exist_ok=True)
model.save("models/plant_disease_model.h5")

# Save class indices (important for predictions)
with open("models/class_indices.json", "w") as f:
    json.dump(train_generator.class_indices, f)

print("✅ Model trained and saved!")
print(f"Best model saved as: models/best_model.h5")
print(f"Final model saved as: models/plant_disease_model.h5")
print(f"Class indices saved as: models/class_indices.json")
