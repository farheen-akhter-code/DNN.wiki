# 🤖 Deep Neural Network (DNN): Classifying the Iris Dataset 🌸

Welcome to the next workshop in your AI journey! In this workshop, you'll learn how to use a **Deep Neural Network (DNN)** to classify the famous **Iris dataset**.

## 🖥️ What You’ll Learn 🎓
✅ What a **Deep Neural Network (DNN)** is and how it works.  
✅ How to **build and train** a DNN using **TensorFlow/Keras**.  
✅ How to **evaluate the model’s performance** on the Iris dataset.  

---

## 🚀 Why Use a Deep Neural Network? 🌟
DNNs are powerful models that can **learn complex patterns** in data. They are widely used in:  
- **Image Recognition** (Face ID, self-driving cars 🚗)  
- **Speech Recognition** (Siri, Alexa 🎙️)  
- **Medical Diagnosis** (Detecting diseases from X-rays 🏥)  

Even though the **Iris dataset** is simple, using a **DNN** will help you understand the basics of **deep learning**, preparing you for more advanced AI projects!  

---

# 📖 Understanding Neural Networks  
## What is a Neuron? 🧠  
A **neuron** is the basic unit of a neural network. It **receives input, processes it, and sends output** to the next neuron. Think of it like a brain cell that helps in decision-making!  

![Neuron](https://github.com/user-attachments/assets/aee4aa5f-4a4d-488f-b486-d22653bc4450)

## Comparing Neuron with Human brain
![hq720](https://github.com/user-attachments/assets/a46ee530-a1bd-4fc0-854a-2e9b7793595c)

---

# 🛠️ Key Terms in Deep Neural Networks 📖  

| Term | Meaning | Example |
|------|---------|---------|
| **Model** 🤖 | The AI brain that learns from data and makes predictions. | A trained model classifies flowers 🌸 |
| **Dense Layer** 🏗️ | A layer where every neuron connects to every neuron in the next layer. | A classroom where everyone communicates |
| **Epochs** 🔄 | The number of times the model sees the entire dataset. | Practicing math 50 times to improve 📚 |
| **Optimizer** ⚙️ | Adjusts weights to improve learning. | Adjusting basketball shots to score more 🏀 |
| **Loss Function** ❌ | Measures how wrong predictions are. | A test score showing mistakes |

---

## 📷 Deep Neural Network Visual Representation
![How-Neural-Network-relate-with-Human-Brain-Source-Google-Images-2019](https://github.com/user-attachments/assets/c5103656-337f-4e24-8aa6-93e62dc9e8a6)

### Neural Network Structure 🔗  
A Deep Neural Network (DNN) is made of **three main parts**:  
✅ **Input Layer** – Takes in data (like flower measurements).  
✅ **Hidden Layers** – Learns patterns in the data.  
✅ **Output Layer** – Predicts the final result (like flower type).  

---

# 📝 Step-by-Step Guide 📚  

## 1️⃣ Verify if TensorFlow/Keras installed 📦
 
```python
python -c "import tensorflow as tf; print(tf.__version__)"
```

## 2️⃣ Load the Dataset 📂

Now, let’s **load and view the Iris dataset**. The Iris dataset contains flower measurements (sepal length, sepal width, petal length, and petal width) and their corresponding species.

### **📌 Import Required Libraries**
We need the following libraries to work with the dataset:

```python
# Import pandas for handling data in table format
import pandas as pd

# Import the Iris dataset from sklearn library
from sklearn.datasets import load_iris

# Import train_test_split to split the dataset into training and testing sets
from sklearn.model_selection import train_test_split

# Import OneHotEncoder to convert categorical labels into numerical format
from sklearn.preprocessing import OneHotEncoder

# Import TensorFlow for building and training the deep neural network
import tensorflow as tf

# Import required modules from Keras to build the model
from tensorflow.keras.models import Sequential  # To define a sequential model
from tensorflow.keras.layers import Dense       # To add fully connected layers

print("Libraries imported successfully! 🎉")  # Confirm that all required libraries are imported
```
# 📌 Load the Dataset  

Now, we load the **Iris dataset** from **scikit-learn** and convert it into a **Pandas DataFrame**.

## 📌 Load the Dataset in Python

```python
# Import required libraries
import pandas as pd
from sklearn.datasets import load_iris

# Load the Iris dataset from sklearn
iris = load_iris()

# Convert the dataset into a Pandas DataFrame for easier handling
data = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add the species column (target labels) to the dataset
data['species'] = iris.target

print("Dataset loaded successfully! 🎉")  # Confirm dataset is loaded
```
### 📌 **What Happened?** 🎉  

- We **loaded the Iris dataset** and stored it in a **Pandas DataFrame**.  
- We **added species labels** to the dataset so we can classify them.  

# 📌 View the Dataset  

To see the **first five rows** of the dataset, run:

## 📌 View the First Five Rows in Python  

```python
# Display the first 5 rows of the dataset
display(data.head())  # Shows an overview of the dataset
```
### 📌 **What Happened?** 🎉  

We displayed the **first 5 rows** of the dataset, including:  

- **Sepal length**  
- **Sepal width**  
- **Petal length**  
- **Petal width**  
- **Species classification**  

### 🔹 **Expected Output:**  

| sepal length (cm) | sepal width (cm) | petal length (cm) | petal width (cm) | species |
|-------------------|----------------|------------------|----------------|---------|
| 5.1 | 3.5 | 1.4 | 0.2 | 0 |
| 4.9 | 3.0 | 1.4 | 0.2 | 0 |
| 4.7 | 3.2 | 1.3 | 0.2 | 0 |
| 4.6 | 3.1 | 1.5 | 0.2 | 0 |
| 5.0 | 3.6 | 1.4 | 0.2 | 0 |

### 📌 **What do the species numbers mean?**  

- **0 → Setosa** 🌸  
- **1 → Versicolor** 🌿  
- **2 → Virginica** 🌺  


## 🏗️ 3️⃣ Build the DNN Model

Now, we create a **Deep Neural Network (DNN)** to classify flowers based on their features.

## 📌 Define the DNN Model
A **DNN** consists of:
✅ **An input layer** – Takes in 4 features (sepal & petal measurements).  
✅ **Hidden layers** – Learns patterns from the data.  
✅ **An output layer** – Predicts 3 classes (Setosa, Versicolor, Virginica).  

```python
# Import necessary libraries from TensorFlow and Keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Create the DNN model
model = Sequential([

    # First Dense layer (input layer)
    # 10 neurons, activation function: ReLU, input has 4 features (sepal & petal measurements)
    Dense(10, activation='relu', input_shape=(4,)),

    # Second Dense layer (hidden layer)
    # 10 neurons, activation function: ReLU
    Dense(10, activation='relu'),

    # Third Dense layer (output layer)
    # 3 neurons (one for each flower type), activation function: softmax (used for multi-class classification)
    Dense(3, activation='softmax')
])

print("DNN model created successfully! 🎉")  # Confirm model creation
```

### 📌 **What Happened?** 🎉  

- We built a **Deep Neural Network (DNN)** with **multiple layers**.  
- The **input layer** takes in **4 numerical features** (sepal & petal measurements).  
- The **hidden layer** applies the **ReLU activation function** to learn patterns.  
- The **output layer** uses the **softmax activation function** to classify the flower into **3 possible species**.  

## 🏋️ 4️⃣ Train the Model  

Now, it’s time to **train the model**! We’ll run it for **50 epochs** to help the network learn patterns from the dataset.

## 📌 Train the Model in Python

```python
# Train the model
history = model.fit(X_train, y_train_encoded, epochs=50, batch_size=8, validation_split=0.2)
```
### 📌 **What Happened?** 🎉  

- The model **learns patterns** from the **training dataset**.  
- **Epochs** refer to the **number of times** the model has seen the entire dataset.  
- The `batch_size=8` means the model processes data in groups of **8 samples** before updating weights.  

# 🎯 5️⃣ Test the Model  

Now, we **evaluate the model** on the **test dataset** to check its accuracy.

## 📌 Evaluate the Model in Python

```python
# Evaluate the model on test data
loss, accuracy = model.evaluate(X_test, y_test_encoded)

# Print test accuracy
print(f"Test Accuracy: {accuracy * 100:.2f}% 🎉")
```
### 📌 **What Happened?** 🎉  

- The model **predicts the flower species** based on unseen test data.  
- The **accuracy score** tells us how well the model classifies new flowers.  
- If accuracy is **high**, the model is performing well! 🚀  

# 🌟 What’s Next?

Now that you’ve learned **Deep Neural Networks**, here are two powerful networks to explore:

## 🖼️ Convolutional Neural Networks (CNNs)

✅ Used for **image classification** (Face Recognition, Self-Driving Cars 🚗).

![CNN](https://upload.wikimedia.org/wikipedia/commons/6/63/Typical_cnn.png)

## 🔁 Recurrent Neural Networks (RNNs)

✅ Used for **text & speech processing** (Siri, Chatbots, and Language Translation 🗣️).

![RNN](https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/Recurrent_neural_network_unfold.svg/640px-Recurrent_neural_network_unfold.svg.png)

---

# ❓ Questions? 🤔

If you have any doubts or issues, feel free to ask! Let’s continue our **AI journey**! 🚀🎓



