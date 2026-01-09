# Planar Data Classification with One Hidden Layer: Detailed Explanation

This document provides a comprehensive explanation of classifying planar (2D) data using a neural network with one hidden layer, as covered in the referenced HTML file.

## 1. Introduction
Planar data classification involves separating data points in a 2D plane into distinct classes. A neural network with one hidden layer can learn non-linear boundaries, outperforming simple linear classifiers.

## 2. Problem Statement
Given a set of 2D points, the goal is to classify each point into one of two classes. The data is not linearly separable, so a non-linear model is required.

## 3. Neural Network Architecture
- **Input Layer**: 2 units (for $x_1$ and $x_2$)
- **Hidden Layer**: $n_h$ units (commonly 4)
- **Output Layer**: 1 unit (binary classification)

## 4. Forward Propagation
- **Hidden Layer**:
  - $Z^{[1]} = W^{[1]}X + b^{[1]}$
  - $A^{[1]} = \tanh(Z^{[1]})$
- **Output Layer**:
  - $Z^{[2]} = W^{[2]}A^{[1]} + b^{[2]}$
  - $A^{[2]} = \sigma(Z^{[2]})$

## 5. Cost Function
- Use cross-entropy loss for binary classification:
  $$ J = -\frac{1}{m} \sum_{i=1}^m [y^{(i)} \log(\hat{y}^{(i)}) + (1-y^{(i)}) \log(1-\hat{y}^{(i)})] $$

## 6. Backward Propagation
- Compute gradients for each parameter using the chain rule:
  - $dZ^{[2]} = A^{[2]} - Y$
  - $dW^{[2]} = \frac{1}{m} dZ^{[2]} (A^{[1]})^T$
  - $db^{[2]} = \frac{1}{m} \sum dZ^{[2]}$
  - $dZ^{[1]} = (W^{[2]})^T dZ^{[2]} * (1 - (A^{[1]})^2)$
  - $dW^{[1]} = \frac{1}{m} dZ^{[1]} X^T$
  - $db^{[1]} = \frac{1}{m} \sum dZ^{[1]}$

## 7. Parameter Update
- Update weights and biases using gradient descent:
  - $W := W - \alpha dW$
  - $b := b - \alpha db$
- $\alpha$ is the learning rate.

## 8. Implementation Steps
1. Initialize parameters
2. Loop for a number of iterations:
   - Forward propagation
   - Compute cost
   - Backward propagation
   - Update parameters
3. Use the trained model to make predictions

## 9. Visualization
- Plot the decision boundary to visualize how the model separates the classes.
- Compare with linear classifiers to see the improvement.

## 10. Insights
- A neural network with one hidden layer can learn complex, non-linear boundaries.
- The number of hidden units ($n_h$) affects the model's capacity.
- Proper initialization and learning rate are important for convergence.

## 11. Summary
Classifying planar data with a neural network demonstrates the power of even simple neural architectures for non-linear problems. This foundational example is a stepping stone to more complex deep learning models.

---

This file provides a detailed, step-by-step explanation of planar data classification with a one-hidden-layer neural network, suitable for study or project documentation.