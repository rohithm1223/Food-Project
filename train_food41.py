import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

dataset_path = "archive/images"

IMG_SIZE = (160,160)
BATCH_SIZE = 16
EPOCHS = 20

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train = datagen.flow_from_directory(dataset_path,
                                     target_size=IMG_SIZE,
                                     batch_size=BATCH_SIZE,
                                     subset="training")

val = datagen.flow_from_directory(dataset_path,
                                   target_size=IMG_SIZE,
                                   batch_size=BATCH_SIZE,
                                   subset="validation")

base = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(160,160,3)
)

model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dense(train.num_classes, activation="softmax")
])

model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

model.fit(train, validation_data=val, epochs=EPOCHS)

model.save("food41_model.h5")
print("Training Done")