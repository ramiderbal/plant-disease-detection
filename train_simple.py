import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os
import json

# Paths
DATA_DIR = "data"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Data preprocessing + augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

# Get disease class folders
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
    classes=disease_classes
)

# Validation set
val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    classes=disease_classes
)

print(f"Found {train_generator.samples} training images")
print(f"Found {val_generator.samples} validation images")
print(f"Number of classes: {train_generator.num_classes}")

# Create a simple CNN model (avoiding MobileNetV2 to prevent BatchNorm issues)
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(train_generator.num_classes, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Print model summary
model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/simple_model.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=3,
        verbose=1
    )
]

# Train
print("Starting training with simple CNN...")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15,
    callbacks=callbacks
)

# Save final model
os.makedirs("models", exist_ok=True)
model.save("models/simple_plant_disease_model.h5")

# Save class indices
with open("models/simple_class_indices.json", "w") as f:
    json.dump(train_generator.class_indices, f)

print("✅ Simple model trained and saved!")
print(f"Best model saved as: models/simple_model.h5")
print(f"Final model saved as: models/simple_plant_disease_model.h5")
print(f"Class indices saved as: models/simple_class_indices.json")