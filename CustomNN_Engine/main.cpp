#include "Matrix.hpp"
#include "Layer.hpp"
#include "NeuralNetwork.hpp"
#include <iostream>
#include <vector>

int main() {
    try {
        std::cout << "creating network to try XOR\n";
        NeuralNetwork nn;
        nn.add_layer(Layer(2, 6, "relu")); // 1era capa: 2 entradas, 6 neuronas
		nn.add_layer(Layer(6, 1, "sigmoid")); // 2nda capa: 6 entradas, 1 salida

        // datos de entrenamiento para el XOR
        std::vector<Matrix> inputs(4, Matrix(2, 1));
        inputs[0].data = { 0.0, 0.0 }; // Se espera: 0
        inputs[1].data = { 0.0, 1.0 }; // Se espera: 1
        inputs[2].data = { 1.0, 0.0 }; // Se espera: 1
        inputs[3].data = { 1.0, 1.0 }; // Se espera: 0

		// salidas esperadas para el XOR
        std::vector<Matrix> targets(4, Matrix(1, 1));
        targets[0].data = { 0.0 };
        targets[1].data = { 1.0 };
        targets[2].data = { 1.0 };
        targets[3].data = { 0.0 };

        std::cout << "training network (10,000 loops)\n";
        double learning_rate = 0.1;

        for (int epoch = 0; epoch < 10000; ++epoch) {
            for (size_t i = 0; i < inputs.size(); ++i) {
                // forward pass
                Matrix prediction = nn.forward(inputs[i]);

                // gradiente del error (Prediccion - Target)
                Matrix error_grad(1, 1);
                error_grad.data = { prediction.data[0] - targets[i].data[0] };

                // backward pass
                nn.backward(error_grad, learning_rate);
            }
        }
        std::cout << "training completed\n\n";

        std::cout << "FINAL PREDICTIONS:\n";
        for (size_t i = 0; i < inputs.size(); ++i) {
            Matrix final_pred = nn.forward(inputs[i]);
            std::cout << "Input: [" << inputs[i].data[0] << ", " << inputs[i].data[1] << "] -> "
                << "Prediction: " << final_pred.data[0]
                << " (Time: " << targets[i].data[0] << ")\n";
        }

    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
    }

    std::cout << "\n End";
    std::cin.get();
    return 0;
}