#include "Layer.hpp"

Layer::Layer(int input_size, int output_size, std::string act_func)
    : weights(output_size, input_size, true),
    biases(output_size, 1),
    last_input(1, 1), last_z(1, 1), last_a(1, 1)
{
    activation = act_func;
}

Matrix Layer::forward(const Matrix& input) {
    last_input = input;
    Matrix z = weights.dot(input);
    last_z = z.add(biases);

    if (activation == "relu") {
        last_a = last_z.relu();
    }
    else if (activation == "sigmoid") {
        last_a = last_z.sigmoid();
    }
    else {
        last_a = last_z;
    }
    return last_a;
}

Matrix Layer::backward(const Matrix& output_gradient, double learning_rate) {
    Matrix dZ(output_gradient.rows, output_gradient.cols);

    if (activation == "relu") {
        Matrix relu_deriv = last_z.relu_derivative();
        for (int i = 0; i < dZ.rows * dZ.cols; ++i) {
            dZ.data[i] = output_gradient.data[i] * relu_deriv.data[i];
        }
    }
    else if (activation == "sigmoid") {
        Matrix sig_deriv = last_z.sigmoid_derivative();
        for (int i = 0; i < dZ.rows * dZ.cols; ++i) {
            dZ.data[i] = output_gradient.data[i] * sig_deriv.data[i];
        }
    }
    else {
        dZ = output_gradient;
    }

    Matrix input_T = last_input.transpose();
    Matrix dW = dZ.dot(input_T);

    Matrix W_T = weights.transpose();
    Matrix dX = W_T.dot(dZ);

    for (int i = 0; i < weights.rows * weights.cols; ++i) {
        weights.data[i] -= learning_rate * dW.data[i];
    }
    for (int i = 0; i < biases.rows * biases.cols; ++i) {
        biases.data[i] -= learning_rate * dZ.data[i];
    }

    return dX;
}