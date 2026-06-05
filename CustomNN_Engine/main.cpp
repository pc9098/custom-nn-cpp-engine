#include "Matrix.hpp"
#include "Layer.hpp"
#include "NeuralNetwork.hpp"
#include <iostream>
#include <vector>

int main() {
    try {
        std::cout << "CREANDO RED PARA COMPROBAR XOR\n";
        NeuralNetwork nn;
        nn.add_layer(Layer(2, 6, "relu")); // 1era capa: 2 entradas, 6 neuronas
		nn.add_layer(Layer(6, 1, "sigmoid")); // 2nda capa: 6 entradas, 1 salida

        // Datos de entrenamiento para el XOR
        std::vector<Matrix> inputs(4, Matrix(2, 1));
        inputs[0].data = { 0.0, 0.0 }; // Se espera: 0
        inputs[1].data = { 0.0, 1.0 }; // Se espera: 1
        inputs[2].data = { 1.0, 0.0 }; // Se espera: 1
        inputs[3].data = { 1.0, 1.0 }; // Se espera: 0

		// Salidas esperadas para el XOR
        std::vector<Matrix> targets(4, Matrix(1, 1));
        targets[0].data = { 0.0 };
        targets[1].data = { 1.0 };
        targets[2].data = { 1.0 };
        targets[3].data = { 0.0 };

        std::cout << "--- ENTRENANDO LA RED (10,000 épocas) ---\n";
        double learning_rate = 0.1;

        for (int epoch = 0; epoch < 10000; ++epoch) {
            for (size_t i = 0; i < inputs.size(); ++i) {
                // Forward pass
                Matrix prediction = nn.forward(inputs[i]);

                // Gradiente del error (Prediccion - Target)
                Matrix error_grad(1, 1);
                error_grad.data = { prediction.data[0] - targets[i].data[0] };

                // Backward pass
                nn.backward(error_grad, learning_rate);
            }
        }
        std::cout << "Entrenamiento completado\n\n";

        std::cout << "PREDICCIONES FINALES DEL MOTOR:\n";
        for (size_t i = 0; i < inputs.size(); ++i) {
            Matrix final_pred = nn.forward(inputs[i]);
            std::cout << "Entrada: [" << inputs[i].data[0] << ", " << inputs[i].data[1] << "] -> "
                << "Prediccion: " << final_pred.data[0]
                << " (Esperado: " << targets[i].data[0] << ")\n";
        }

    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
    }

    std::cout << "\n Pulsa Enter para salir...";
    std::cin.get();
    return 0;
}