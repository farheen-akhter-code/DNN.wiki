# 🚀✨ Ultimate Deep Neural Network (DNN) Workshop for Beginners! 🌸✨
---

## 🎯 Goal

📊 Learn how to **build, train, and visualize** a Deep Neural Network (DNN) using TensorFlow and Keras. No prior experience needed—just bring your curiosity and creativity! 🚀

---
## 📌 What You Will Learn 🧠💡

✅ What datasets are and why they matter 📂

✅ How to **prepare and process** real-world data 🔍

✅ How to **build** a Deep Neural Network 🏗️

✅ How to **train and evaluate** the DNN 🔄

✅ How to **visualize** training results 📈

✅ Hands-on coding with **Google Colab** for easy Python use 💻

---

## 📚 1. Key Terminologies in Deep Neural Networks 🧠

### What are the Essential DNN Concepts? 🤖

Understanding the key terminologies in Deep Neural Networks (DNN) is crucial before building and training models. Here are some fundamental concepts:

🔹 Neurons – The building blocks of neural networks that receive inputs, process them, and produce outputs. 🧠

🔹 Layers – Different levels in a neural network, including input, hidden, and output layers. 🏗️

🔹 Activation Function – Determines whether a neuron should activate or not (e.g., ReLU, Sigmoid, Softmax). ⚡

🔹 Weights & Biases – Parameters that are adjusted during training to improve predictions. ⚖️

🔹 Forward Propagation – The process of passing input data through the network to generate an output. ➡️

🔹 Loss Function – Measures how well the network's predictions match the actual values (e.g., Mean Squared Error, Cross-Entropy Loss). ❌

🔹 Optimizer – A method for adjusting weights and biases to minimize loss (e.g., Adam, SGD). 🔄

🔹 Backpropagation – The technique used to update network parameters by propagating errors backward. 🔙

🔹 Epochs & Batch Size – Defines how many times the network trains on the entire dataset and how much data is processed at a time. 🔁

💡 Think: How do these concepts work together to train an AI model? 🤔

### 🖼️ Deep Neural Network Visual Representation

<img src="https://github.com/user-attachments/assets/c5103656-337f-4e24-8aa6-93e62dc9e8a6" alt="How Neural Network relates with Human Brain" width="700">

Source: [Google Images](https://www.researchgate.net/figure/How-Neural-Network-relate-with-Human-Brain-Source-Google-Images-2019_fig1_338015239)

### Neural Network Structure 🔗 
 
A Deep Neural Network (DNN) is made of **three main parts**: 
 
✅ **Input Layer** – Takes in data (like flower measurements).  

✅ **Hidden Layers** – Learns patterns in the data.  

✅ **Output Layer** – Predicts the final result (like flower type).  

---
## 🔍 2. Hands-on: Exploring a Real Dataset

### 🚀 Step 1: Open [Google Colab](https://colab.research.google.com/)

1️⃣ Open your browser and go to **[Google Colab](https://colab.research.google.com/)**.

2️⃣ Click **+ New notebook**.

---

## 💾 3. Loading the Iris Dataset

### Step 2: Add a New Code Cell

1️⃣ Click **+ Code** in the top left to add a new code cell.

2️⃣ Copy and paste the following code into the new code cell.

[ChatGPT Code Conversation](https://chatgpt.com/share/67c906e3-6300-8008-8dc1-d5aa700b0dce)

```python
import pandas as pd
from sklearn.datasets import load_iris

# Load the dataset
dataset = load_iris()
data = pd.DataFrame(dataset.data, columns=dataset.feature_names)
data['species'] = dataset.target
print("Dataset loaded successfully! 🎉")
```

### Step 3: Run the Code

▶ Click **Run** ▶ and check the output!

---
## 🏗️ 4. Building the DNN Model

### Step 4: Add a New Code Cell

[ChatGPT Code Conversation](https://chatgpt.com/share/67c90811-dfa8-8008-bd94-c63b3bbc4670)

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Define the DNN model
model = Sequential([
    Dense(10, activation='relu', input_shape=(4,)),
    Dense(10, activation='relu'),
    Dense(3, activation='softmax')
])

print("DNN model created successfully! 🎉")
```

### Step 5: Run the Code

▶ Click **Run** ▶ to create the model.

---
## 🎯 5. Training the DNN Model

### Step 6: Add a New Code Cell

[ChatGPT Code Conversation](https://chatgpt.com/share/67cb97b0-cc34-8008-a86f-c8bb76ad6758)

```python
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Prepare the data
X_train, X_test, y_train, y_test = train_test_split(dataset.data, dataset.target, test_size=0.2)
y_train_encoded = to_categorical(y_train, num_classes=3)
y_test_encoded = to_categorical(y_test, num_classes=3)

# Compile and train the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train_encoded, epochs=50, batch_size=8, validation_split=0.2)
```

### Step 7: Run the Code

▶ Click **Run** ▶ to train the model.

---

## 📈 6. Visualizing Training Progress

### Step 8: Add a New Code Cell

[ChatGPT Code Conversation](https://chatgpt.com/share/67cfa74e-b278-8008-8861-7c27a38e8f5f)

```python
import matplotlib.pyplot as plt
plt.plot(history.history['loss'])
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Progress')
plt.show()
```

### Step 9: Run the Code

▶ Click **Run** ▶ to visualize the learning curve.

The following graph shows the **loss (error) reduction** during training. The loss function helps us understand how well the Deep Neural Network (DNN) is learning over time.

<img src="https://github.com/user-attachments/assets/cb39433e-788d-44e3-bfa7-a5b6af02a496" alt="Training Progress - Loss Reduction" width="700">

- The **X-axis (Epochs)** represents the number of training iterations, and the **Y-axis (Loss)** represents the remaining error in the model’s predictions. 

- The decreasing trend indicates that the model is learning and improving!

---

## 🏆 7. Evaluating the Model

### Step 10: Add a New Code Cell

[ChatGPT Code Conversation](https://chatgpt.com/share/67cfa6c0-43d8-8008-9a03-b6bd05ffbebb)

```python
loss, accuracy = model.evaluate(X_test, y_test_encoded)
print(f"Test Accuracy: {accuracy * 100:.2f}% 🎉")
```

### Step 11: Run the Code

▶ Click **Run** ▶ to check the model's performance.

---

## 🔮 8. Making Predictions

### Step 12: Add a New Code Cell

[ChatGPT Code Conversation](https://chatgpt.com/share/67cfa5c0-d644-8008-9a02-9c1180e2f9c6)

```python
import numpy as np

new_sample = np.array([[5.0, 3.2, 1.3, 0.2]])
prediction = model.predict(new_sample)
predicted_class = np.argmax(prediction)
print(f"Predicted class: {predicted_class} 🎯")
```

### Step 13: Run the Code

▶ Click **Run** ▶ to predict a flower species.

---
## 🎉 Wrap-Up & Next Steps

🎯 Congratulations! You’ve just built and trained your first Deep Neural Network! 🚀

✅ Loaded and prepared the dataset 📂

✅ Built a deep learning model 🏗️

✅ Trained the model 🔄

✅ Evaluated its accuracy 📊

✅ Made predictions 🎯

## 📌 **Next Steps:**

- Try different datasets 📂
- Experiment with model architectures 🏗️
- Tune hyper parameters for better accuracy ⚙️

📚 **Additional AI Resources:**

- [[TensorFlow Documentation](https://www.tensorflow.org/)](https://www.tensorflow.org/)
- [[Keras Documentation](https://keras.io/)](https://keras.io/)
- [[Deep Learning Book by Ian Goodfellow](https://www.deeplearningbook.org/)](https://www.deeplearningbook.org/)

🚀 Keep learning and see you at the next workshop! 🎉