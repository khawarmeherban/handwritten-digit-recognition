import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load model
model = tf.keras.models.load_model("model.h5")

# Load test data
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_test = x_test / 255.0

# Pick random image
index = np.random.randint(0, len(x_test))
image = x_test[index]

# Prediction
prediction = model.predict(image.reshape(1,28,28,1))
predicted_digit = np.argmax(prediction)

# Show result
plt.imshow(image, cmap='gray')
plt.title(f"Predicted Digit: {predicted_digit}")
plt.axis('off')
plt.show()
