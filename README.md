# Custom Deep Learning Engine from Scratch in C++

A lightweight, high-performance Neural Network engine built in native **C++17** from scratch with **zero external dependencies**. This project demonstrates the implementation of mathematical optimization, multivariable calculus, and low-level software engineering concepts applied to Artificial Intelligence.

## 🚀 Key Engineering Features

* **CPU Cache Locality Optimization:** Matrix multiplication (`dot` product) is implemented using an optimized `(i, k, j)` loop order rather than the naive `(i, j, k)`. This ensures sequential memory access of data structures stored in contiguous 1D vectors, drastically reducing CPU cache misses and boosting execution speed.
* **He/Xavier Initialization:** Weights are dynamically initialized using a Gaussian normal distribution scaled by the input layer size ($\sigma = \sqrt{2/n}$). This stabilizes the variance of the signal across deep layers, preventing vanishing/exploding gradients when using ReLU.
* **Modular Layer Abstraction:** Implements a clean `Layer` and `NeuralNetwork` architecture similar to modern frameworks like PyTorch, decoupling the forward pass, activation functions, and the backpropagation chain rule.

## 🧠 Mathematical Architecture Implemented

* **Forward Propagation:** $Z = W \cdot X + b \rightarrow A = f(Z)$
* **Activation Functions:** * Rectified Linear Unit (**ReLU**) & its derivative for hidden layers.
  * **Sigmoid** & its derivative for binary probability output.
* **Backward Propagation:** Multi-layer gradient descent using the **Chain Rule** to compute partial derivatives:
  * $\frac{\partial E}{\partial W} = dZ \cdot X^T$
  * $\frac{\partial E}{\partial X_{\text{prev}}} = W^T \cdot dZ$

## 📊 Verification: Solving the Non-Linear XOR Problem

To verify the mathematical correctness of the engine, the network was trained to solve the classic **XOR logical gate**—a non-linearly separable problem that requires spatial distortion through a hidden layer.

### Topology Used:
* **Input Layer:** 2 nodes
* **Hidden Layer:** 6 nodes (ReLU activation)
* **Output Layer:** 1 node (Sigmoid activation)
* **Learning Rate ($\alpha$):** 0.1 over 10,000 epochs

### Final Convergence Results:

| Input (X1, X2) | Prediction (Output) | Expected (Target) | Status |
| :---: | :---: | :---: | :---: |
| **[0, 0]** | 0.0274 | 0 | ✅ Converged |
| **[0, 1]** | 0.9896 | 1 | ✅ Converged |
| **[1, 0]** | 0.9898 | 1 | ✅ Converged |
| **[1, 1]** | 0.0071 | 0 | ✅ Converged |

*The engine achieved complete mathematical convergence, mapping the non-linear boundaries perfectly.*

## 🛠️ How to Compile and Run (Windows/Visual Studio)

1. Clone the repository.
2. Open the solution in **Visual Studio**.
3. Switch the build configuration from `Debug` to **`Release`** (crucial to enable compiler optimizations like `-O3`).
4. Press **F5** to compile and run the verification test.

## 🗺️ Roadmap / Next Steps
- [ ] Implement `pybind11` to create Python bindings (call this C++ engine directly from Python/Jupyter Notebooks).
- [ ] Add Mean Squared Error (MSE) and Cross-Entropy Loss classes.
- [ ] Implement Matrix Multi-threading using OpenMP.
