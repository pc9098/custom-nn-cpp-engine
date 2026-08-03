#include "NeuralNetwork.hpp"

void NeuralNetwork::add_layer(const Layer& layer) {
    layers.push_back(layer);
}

// recorro las capas en orden (foward pass)
Matrix NeuralNetwork::forward(const Matrix& input) {
    Matrix current_activation = input;
    for (size_t i = 0; i < layers.size(); ++i) {
        current_activation = layers[i].forward(current_activation);
    }
    return current_activation;
}

// recorro las capas en orden inverso (backward pass)
void NeuralNetwork::backward(const Matrix& error_gradient, double learning_rate) {
    Matrix current_gradient = error_gradient;
    for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {
        current_gradient = layers[i].backward(current_gradient, learning_rate);
    }
}