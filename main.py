# ===============================
# 1. Import Libraries
# ===============================
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.constraints import MaxNorm
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.utils import to_categorical

# ===============================
# 2. Load Dataset
# ===============================
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# ===============================
# 3. Preprocess Data
# ===============================

# Convert from integers to floats
x_train = x_train.astype('float32')
x_test = x_test.astype('float32')

# Normalize images to range 0–1
x_train /= 255
x_test /= 255

# Check shapes
print("x_train shape:", x_train.shape)
print(x_train.shape[0], "train samples")
print(x_test.shape[0], "test samples")

# One-hot encode labels
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)
num_classes = y_test.shape[1]

# ===============================
# 4. Model Building
# ===============================
model = Sequential()

model.add(Conv2D(32, (3, 3), input_shape=(32, 32, 3),
                 activation='relu', padding='same'))
model.add(Dropout(0.2))

model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(Dropout(0.2))

model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
model.add(Dropout(0.2))

model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(1024, activation='relu', kernel_constraint=MaxNorm(3)))
model.add(Dropout(0.2))
model.add(Dense(num_classes, activation='softmax'))

# ===============================
# 5. Compile Model
# ===============================
epochs = 25
learning_rate = 0.01
decay = learning_rate / epochs

optimizer = SGD(
    learning_rate=learning_rate,
    momentum=0.9,
    decay=decay
)

model.compile(
    loss='categorical_crossentropy',
    optimizer=optimizer,
    metrics=['accuracy']
)

# Model summary
print(model.summary())

# ===============================
# 6. Train Model
# ===============================
model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=epochs,
    batch_size=64
)

# ===============================
# 7. Evaluate Model
# ===============================
scores = model.evaluate(x_test, y_test, verbose=0)
print("Accuracy: %.2f%%" % (scores[1] * 100))
