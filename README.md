# Machine Learning Algorithms from Scratch in C++

This project provides a simple, dependency-free implementation of foundational Machine Learning algorithms written entirely from scratch in C++. It relies only on the C++ Standard Library, making it a great resource for understanding the mathematical and algorithmic foundations behind these models without relying on external libraries like Eigen or scikit-learn.

## Features

This project includes implementations of:

1. **Linear Regression**:
   - Uses Mean Absolute Error (MAE) as the loss function.
   - Implements Gradient Descent for optimization.

2. **Logistic Regression**:
   - Inherits from `LinearRegression`.
   - Uses the Sigmoid activation function.
   - Implements Binary Cross-Entropy Loss for optimization.

3. **Softmax Regression (Multinomial Logistic Regression)**:
   - Inherits from `LinearRegression`.
   - Uses the Softmax activation function for multi-class probability distributions.
   - Implements Categorical Cross-Entropy Loss.
   - Converts labels to One-Hot encoding automatically during training.

### Matrix Operations

To support the algorithms, the project implements its own minimal matrix algebra system using `std::vector<std::vector<double>>`. Functions include:
- `Matmul`: Matrix multiplication
- `Transpose`: Matrix transposition
- `Matadd` / `Matsub`: Element-wise matrix addition and subtraction
- `MatMulSca` / `MataddSca` / `MatDivSca`: Scalar operations on matrices
- `Matsum`: Row-wise or column-wise summation
- `Flatten`: Flatten a 2D matrix into a 1D vector
- `MatClip`: Clamps values to avoid `log(0)` errors during entropy calculation

## How to Compile and Run

Because this project only uses standard C++ headers, you can compile it using any modern C++ compiler (like g++ or clang++).

```bash
# Compile the main.cpp file
g++ main.cpp -o main.exe -O3

# Run the executable
./main.exe
```

## Example Usage

The `main.cpp` file contains a toy dataset demonstrating **Softmax Regression** for weather prediction based on 3 features (e.g., temperature, humidity, wind). It classifies data into 3 classes: Clear (0), Rainy (1), and Cloudy (2).

```cpp
#include <iostream>
#include <vector>

// Define your training data (X) and labels (Y)
vector<vector<double>> X = {
    {0.90, 0.20, 0.10}, // Clear
    {0.20, 0.90, 0.85}, // Rainy
    {0.50, 0.60, 0.40}  // Cloudy
};
vector<vector<double>> y = { {0}, {1}, {2} };

// Initialize Softmax Model (Learning Rate = 0.1, Epochs = 2000)
SoftmaxRegression model(0.1, 2000);

// Train the model
model.fit(X, y);

// Make predictions
vector<vector<double>> X_test = {{0.88, 0.22, 0.12}};
vector<vector<double>> predictions = model.predict(X_test);

// Output the probabilities
printMatrix(predictions);
```

## Customization

You can easily use the provided classes for your own datasets by importing the classes and replacing the `X` and `y` vectors. Make sure your datasets are correctly represented as `std::vector<std::vector<double>>`.

## License

Please refer to the `LICENSE` file for usage restrictions and permissions.
