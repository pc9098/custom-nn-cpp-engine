#include "Matrix.hpp"
#include <random>
#include <stdexcept>
#include <iomanip>
#include <cmath> // Necesario para sqrt() en algunas versiones de compiladores

// Constructor inicializado a ceros
Matrix::Matrix(int r, int c) : rows(r), cols(c), data(r* c, 0.0) {}

// Constructor con opción de inicialización aleatoria (Distribución Normal para pesos de la red)
Matrix::Matrix(int r, int c, bool randomize) : rows(r), cols(c), data(r* c, 0.0) {
    if (randomize) {
        // Generador de números aleatorios con distribución normal (He/Xavier initialization simplificada)
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / r)); // Buena para redes neuronales

        for (int i = 0; i < rows * cols; ++i) {
            data[i] = dist(gen);
        }
    }
}

// Imprimir la matriz de forma elegante
void Matrix::print() const {
    for (int i = 0; i < rows; ++i) {
        std::cout << "[ ";
        for (int j = 0; j < cols; ++j) {
            std::cout << std::fixed << std::setprecision(4) << data[i * cols + j] << " ";
        }
        std::cout << "]\n";
    }
    std::cout << std::endl;
}

// Transposición de la matriz (CORREGIDO)
Matrix Matrix::transpose() const {
    Matrix result(cols, rows);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            result.data[j * rows + i] = data[i * cols + j];
        }
    }
    return result;
}

// Suma de matrices (Element-wise)
Matrix Matrix::add(const Matrix& other) const {
    if (rows != other.rows || cols != other.cols) {
        throw std::invalid_argument("Dimensiones incompatibles para la suma.");
    }

    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        result.data[i] = data[i] + other.data[i];
    }
    return result;
}

// Multiplicación matricial OPTIMIZADA (Orden de bucles i, k, j)
Matrix Matrix::dot(const Matrix& other) const {
    if (cols != other.rows) {
        throw std::invalid_argument("Dimensiones incompatibles para multiplicación matricial (dot product).");
    }

    Matrix result(rows, other.cols);

    // OPTIMIZACIÓN DE CÓDIGO: Usamos el orden i, k, j en lugar del tradicional i, j, k.
    // Esto hace que el acceso a 'other.data' e 'result.data' sea secuencial en memoria,
    // evitando fallos de caché (Cache Misses) y acelerando el cálculo drásticamente.
    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < cols; ++k) {
            double s = data[i * cols + k];
            for (int j = 0; j < other.cols; ++j) {
                result.data[i * other.cols + j] += s * other.data[k * other.cols + j];
            }
        }
    }
    return result;
}