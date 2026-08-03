#ifndef NEURALNETWORK_HPP
#define NEURALNETWORK_HPP

#include "Layer.hpp"
#include <vector>

class NeuralNetwork {
public:
    std::vector<Layer> layers;

    void add_layer(const Layer& layer);

	// move data forward through the network
    Matrix forward(const Matrix& input);

	// train all network layers using backpropagation
    void backward(const Matrix& error_gradient, double learning_rate);
};

#endif