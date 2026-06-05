#ifndef NEURALNETWORK_HPP
#define NEURALNETWORK_HPP

#include "Layer.hpp"
#include <vector>

class NeuralNetwork {
public:
    std::vector<Layer> layers;

    // Añadir una capa a la red
    void add_layer(const Layer& layer);

    // Pasar datos por toda la red
    Matrix forward(const Matrix& input);

    // Entrenar toda la red con un unico dato
    void backward(const Matrix& error_gradient, double learning_rate);
};

#endif