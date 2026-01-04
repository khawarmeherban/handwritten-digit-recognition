# gui_digit.py
import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model("model.h5")

# Create main window
root = tk.Tk()
root.title("Draw a Digit (0-9)")

# Canvas size
canvas_width = 200
canvas_height = 200

# Tkinter canvas for drawing
canvas = tk.Canvas(root, width=canvas_width, height=canvas_height, bg='white')
canvas.pack()

# Image to draw on
image1 = Image.new("L", (canvas_width, canvas_height), 'white')
draw = ImageDraw.Draw(image1)

# Draw lines on canvas
def paint(event):
    x1, y1 = (event.x - 8), (event.y - 8)
    x2, y2 = (event.x + 8), (event.y + 8)
    canvas.create_oval(x1, y1, x2, y2, fill='black', width=5)
    draw.ellipse([x1, y1, x2, y2], fill='black')

canvas.bind("<B1-Motion>", paint)

# Clear canvas
def clear():
    canvas.delete("all")
    draw.rectangle([0,0,canvas_width,canvas_height], fill='white')

# Predict drawn digit
def predict():
    # Resize to 28x28
    img = image1.resize((28,28))
    img = ImageOps.invert(img)  # Invert colors: black background → white background
    img = np.array(img)
    img = img / 255.0
    img = img.reshape(1,28,28,1)
    
    prediction = model.predict(img)
    digit = np.argmax(prediction)
    result_label.config(text=f"Predicted Digit: {digit}")

# Buttons
btn_predict = tk.Button(root, text="Predict", command=predict)
btn_predict.pack(side='left')

btn_clear = tk.Button(root, text="Clear", command=clear)
btn_clear.pack(side='right')

# Label to show prediction
result_label = tk.Label(root, text="Draw a digit!", font=("Helvetica", 16))
result_label.pack()

root.mainloop()
