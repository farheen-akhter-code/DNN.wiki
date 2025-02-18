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

### Neural Network Structure 🔗  
A Deep Neural Network (DNN) is made of **three main parts**:  
✅ **Input Layer** – Takes in data (like flower measurements).  
✅ **Hidden Layers** – Learns patterns in the data.  
✅ **Output Layer** – Predicts the final result (like flower type).  

![Neuron Diagram](https://upload.wikimedia.org/wikipedia/commons/e/e4/Artificial_neural_network.svg)  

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
![Deep Neural Network](https://upload.wikimedia.org/wikipedia/commons/e/e4/Artificial_neural_network.svg)  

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


