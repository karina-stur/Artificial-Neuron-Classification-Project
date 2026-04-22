# Artificial Neuron Classification Project

## Overview
This project explores the fundamental principles of an **Artificial Neuron** by implementing a binary classifier from scratch. The model is designed to process two-dimensional data and categorize it into one of two linearly separable classes. 

> **Note:** The detailed laboratory report included in this repository (`dirbtinis_neuronas.pdf`) is written in **Lithuanian**.

## Project Objectives
The primary goal was to practically analyze the operation of the artificial neuron model using different activation functions. Key tasks included:
* **Data Generation**: Creating a random two-dimensional dataset with two linearly separable classes.
* **Implementation**: Building an artificial neuron with selectable activation functions.
* **Parameter Optimization**: Finding multiple sets of weights ($w$) and biases ($b$) that ensure 100% classification accuracy.
* **Visualization**: Plotting decision boundaries and the weight vectors that define them.

## Technical Details

### 1. Data Generation
The dataset consists of 20 points split into two classes:
* **Class A (0)**: 10 points randomly distributed in the interval $[0; 2.5]$ for both X and Y coordinates.
* **Class B (1)**: 10 points randomly distributed in the interval $[2.5; 5]$ for both X and Y coordinates.
This configuration ensures the data is clearly linearly separable.

### 2. The Neuron Model
The neuron calculates its output ($a$) based on the formula:
$$a = \sum_{i} w_{i} x_{i} + b$$
Where $w_i$ represents the weights, $x_i$ represents the input signals, and $b$ is the bias.

### 3. Activation Functions
The project compares two different activation methods:
* **Threshold (Step) Function**: Returns 1 if the input $a \ge 0$, otherwise returns 0.
* **Sigmoid Function**: Calculated as $\sigma(a) = \frac{1}{1 + e^{-a}}$. The output is rounded to 0 or 1 for binary classification.

## Results and Visualization
The implementation successfully identifies parameters that yield **100% accuracy** for both activation functions. 

The visualizations (as seen in the report) show:
* **Separating Lines**: Calculated using the equation $y = -\frac{w_0}{w_1}x - \frac{b}{w_1}$.
* **Weight Vectors**: Perpendicular vectors highlighting the direction of the weights ($w_0, w_1$).

## Tools Used
* **Python 3**;
* **NumPy**: For mathematical operations and data generation;
* **Pandas**: For data structure management;
* **Matplotlib**: For generating scatter plots and decision boundary visualizations.

## How to Use
1. Clone the repository.
2. Install dependencies: `pip install numpy pandas matplotlib`.
3. Run the Python script neurono_klasifikacija.py.
4. When prompted, choose the activation function by entering **"slenkstine"** (threshold) or **"sigmoidine"** (sigmoid).

---
*This project was completed by Karina Stūronaitė as part of the Data Science study program at Vilnius University, Faculty of Mathematics and Informatics.*
