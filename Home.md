# 🚀 Ultimate Deep Neural Network (DNN) Workshop for Beginners! 🤖 🌸

Welcome to the ultimate hands-on workshop where you’ll learn how to build and train a Deep Neural Network (DNN) from scratch in Python using TensorFlow and Keras. This is a step-by-step guide that covers everything you need to know, even if you’ve never written code before! Let’s dive in! 🏊‍♂️

Lets build a simple **Deep Neural Network (DNN)** to classify the famous **Iris dataset**.

## 🖥️ Workshop Goal

✅ Understand what a Deep Neural Network (DNN) is and how it works.

✅ Build your own simple DNN to predict outputs from input data.

✅ Learn how to train the DNN using real-world data.

✅ Make predictions on the Iris dataset using the trained model.

✅ Visualize the training process and the results.  

---

## 🧠 What is a Deep Neural Network (DNN)? 

A Deep Neural Network (DNN) is a type of machine learning model designed to recognize patterns. It is made up of layers of neurons, which are simple mathematical functions that process data. Each neuron receives an input, processes it, and passes the result to the next neuron in the network.

### What is a Neuron?
A **neuron** is the basic unit of a neural network. It **receives input, processes it, and sends output** to the next neuron. Think of it like a brain cell that helps in decision-making!  

### Why Use a Deep Neural Network?
DNNs are powerful models that can **learn complex patterns** in data. They are widely used in:  
- **Image Recognition** (Face ID, self-driving cars 🚗)  
- **Speech Recognition** (Siri, Alexa 🎙️)  
- **Medical Diagnosis** (Detecting diseases from X-rays 🏥)  

Even though the **Iris dataset** is simple, using a **DNN** will help you understand the basics of **deep learning**, preparing you for more advanced AI projects!  

### 🛠️ Key Terms in Deep Neural Networks

| Term | Meaning | Example |
|------|---------|---------|
| **Model** 🤖 | The AI brain that learns from data and makes predictions. | A trained model classifies flowers 🌸 |
| **Dense Layer** 🏗️ | A layer where every neuron connects to every neuron in the next layer. | A classroom where everyone communicates |
| **Epochs** 🔄 | The number of times the model sees the entire dataset. | Practicing math 50 times to improve 📚 |
| **Optimizer** ⚙️ | Adjusts weights to improve learning. | Adjusting basketball shots to score more 🏀 |
| **Loss Function** ❌ | Measures how wrong predictions are. | A test score showing mistakes |

### 🖼️ Deep Neural Network Visual Representation

<img src="https://github.com/user-attachments/assets/c5103656-337f-4e24-8aa6-93e62dc9e8a6" alt="How Neural Network relates with Human Brain" width="700">

Source: Google Images, 2019. Retrieved from [Image Link](https://www.researchgate.net/figure/How-Neural-Network-relate-with-Human-Brain-Source-Google-Images-2019_fig1_338015239)

### Neural Network Structure 🔗  
A Deep Neural Network (DNN) is made of **three main parts**: 
 
✅ **Input Layer** – Takes in data (like flower measurements).  
✅ **Hidden Layers** – Learns patterns in the data.  
✅ **Output Layer** – Predicts the final result (like flower type).  

---

## 💻 Step-by-Step Tutorial: Building Your First DNN  

### 🚀 Step 1: Open Google Colab

1. Go to <a href="https://colab.research.google.com/" target="_blank" rel="noopener noreferrer" >Google Colab</a>

➡️ **Right-click the link and select "Open Link in New Tab"**  
➡️ **Or press `CTRL + Click` (Windows/Linux) or `CMD + Click` (Mac)**

2. Click on + New Notebook to create a new notebook.

### Verify if TensorFlow/Keras installed
 
```python
python -c "import tensorflow as tf; print(tf.__version__)"
```
---
### 📦 Step 2: Install and Import Libraries

First, let’s import the libraries we need. We will use TensorFlow for building the DNN and NumPy for handling data.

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

Click ▶ **Run** to load the libraries.

---
## 📊 Step 3: Load the Dataset 

Now, let’s **load and view the Iris dataset**. The Iris dataset contains flower measurements (sepal length, sepal width, petal length, and petal width) and their corresponding species. We load the **Iris dataset** from **scikit-learn** and convert it into a **Pandas DataFrame**.

### 📌 Load the Dataset in Python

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
### 📌 **What Happened?**
- Let's understand our code, [View ChatGPT Conversation](https://chatgpt.com/share/67c906e3-6300-8008-8dc1-d5aa700b0dce).
- We **loaded the Iris dataset** and stored it in a **Pandas DataFrame**.  
- We **added species labels** to the dataset so we can classify them.  

### 📌 View the Dataset  

To see the **first five rows** of the dataset, run:

```python
# Display the first 5 rows of the dataset
display(data.head())  # Shows an overview of the dataset
```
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
---

## 🏗️ Step 4: Build the DNN Model

Now, we create a **Deep Neural Network (DNN)** to classify flowers based on their features.

### 📌 Define the DNN Model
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

### 📌 **What Happened?**

- Lets understand our code,[View ChatGPT Conversation](https://chatgpt.com/share/67c90811-dfa8-8008-bd94-c63b3bbc4670)
- We built a **Deep Neural Network (DNN)** with **multiple layers**.  
- The **input layer** takes in **4 numerical features** (sepal & petal measurements).  
- The **hidden layer** applies the **ReLU activation function** to learn patterns.  
- The **output layer** uses the **softmax activation function** to classify the flower into **3 possible species**.  
---
## 🏋️ Step 5: Train the Model  

Now, it’s time to **train the model**! We’ll run it for **50 epochs** to help the network learn patterns from the dataset.

### 📌 Train the Model in Python

```python
# Train the model
history = model.fit(X_train, y_train_encoded, epochs=50, batch_size=8, validation_split=0.2)
```

### 📌 **What Happened?** 

- Lets understand our code,[View ChatGPT Conversation] (https://chatgpt.com/share/67cb97b0-cc34-8008-a86f-c8bb76ad6758)
- The model **learns patterns** from the **training dataset**.  
- **Epochs** refer to the **number of times** the model has seen the entire dataset.  
- The `batch_size=8` means the model processes data in groups of **8 samples** before updating weights. 
 
Let’s visualize how well the model is learning by plotting the loss function. The loss shows how much error is left in the model’s predictions.

### Create a graph showing the loss (error) during training

```python
plt.plot(history.history['loss'])
plt.xlabel('Epochs')  # X-axis shows the number of iterations
plt.ylabel('Loss')  # Y-axis shows how much error remains
plt.title('Training Progress')
plt.show()  # Display the graph
```

The following graph shows the **loss (error) reduction** during training. The loss function helps us understand how well the Deep Neural Network (DNN) is learning over time.

<img src="https://github.com/user-attachments/assets/cb39433e-788d-44e3-bfa7-a5b6af02a496" alt="Training Progress - Loss Reduction" width="700">

- The **X-axis (Epochs)** represents the number of training iterations, and the **Y-axis (Loss)** represents the remaining error in the model’s predictions. - - The decreasing trend indicates that the model is learning and improving!

Click ▶ **Run** the training process to see this graph dynamically in your notebook.

---
## 🎯 Step 6: Test the Model

Now, we **evaluate the model** on the **test dataset** to check its accuracy.

### 📌 Evaluate the Model in Python

```python
# Evaluate the model on test data
loss, accuracy = model.evaluate(X_test, y_test_encoded)
# Print test accuracy
print(f"Test Accuracy: {accuracy * 100:.2f}% 🎉")
```
---
## 🔮 Step 7: Make Predictions with the Model  

Now that our model is trained, let’s use it to **make predictions** on new flower measurements!

📌 **Predict a New Flower’s Species**  

To predict a **new sample**, we need to provide the model with **sepal length, sepal width, petal length, and petal width**.

### **📝 Predict on a Single Sample**

```python
# Example: New flower measurements (sepal length, sepal width, petal length, petal width)
import numpy as np

new_flower = np.array([[5.0, 3.2, 1.3, 0.2]])  # Example flower measurements

# Make a prediction
prediction = model.predict(new_flower)

# Convert probabilities to class label
predicted_class = np.argmax(prediction)

# Display the result
print(f"Predicted class: {predicted_class} 🎯")
```
### 📌 **Interpret the Prediction**  

The **predicted class** corresponds to one of the species:  

| **Class** | **Species** |
|-----------|------------|
| `0` | Setosa 🌸 |
| `1` | Versicolor 🌿 |
| `2` | Virginica 🌺 |

### **Example Output**
```python 
Predicted class: 0 🎯
```

### 📌 **What Happened?** 

- The model **predicts the flower species** based on unseen test data.  
- The **accuracy score** tells us how well the model classifies new flowers.  
- If accuracy is **high**, the model is performing well! 🚀  

---
## 🎯 Wrap-Up: Congratulations!
You’ve just built and trained your very first Deep Neural Network (DNN)! Here’s what you accomplished:

Built a simple neural network model.
Trained it using basic data.
Visualized the learning progress.
Made predictions using the trained model.
Now you can apply what you’ve learned to more complex datasets and problems. 🚀

---

## 🏁 What’s Next?

Now that you’ve learned **Deep Neural Networks**, here are two powerful networks to explore:

- #### 🖼️ Convolutional Neural Networks (CNNs)

  ✅ Used for **image classification** (Face Recognition, Self-Driving Cars 🚗).

- #### 🔁 Recurrent Neural Networks (RNNs)

  ✅ Used for **text & speech processing** (Siri, Chatbots, and Language 
  Translation 🗣️).

To continue your AI journey, try:

- Using real-world datasets like images or text.
- Experimenting with more complex architectures with more hidden layers.
- Trying different activation functions like sigmoid or tanh.

Remember, the sky’s the limit! Keep practicing, and you’ll soon be creating cutting-edge AI models! 🎉

---

## 📚 Additional Resources

[TensorFlow Documentation](https://www.tensorflow.org/)

[Keras Documentation](https://keras.io/)

[Deep Learning Book by Ian Goodfellow](https://www.deeplearningbook.org/)



