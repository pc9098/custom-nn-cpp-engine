#include "Matrix.hpp"
#include <random>
#include <stdexcept>
#include <iomanip>
#include <cmath> 

// matrix with zeros
Matrix::Matrix(int r, int c) : rows(r), cols(c), data(r* c, 0.0) {}

// fast matrix with random values (He initialization)
Matrix::Matrix(int r, int c, bool randomize) : rows(r), cols(c), data(r* c, 0.0) {
    if (randomize) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / r));

        for (int i = 0; i < rows * cols; ++i) {
            data[i] = dist(gen);
        }
    }
}

// print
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

// transpose
Matrix Matrix::transpose() const {
    Matrix result(cols, rows);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            result.data[j * rows + i] = data[i * cols + j];
        }
    }
    return result;
}

// sum
Matrix Matrix::add(const Matrix& other) const {
    if (rows != other.rows || cols != other.cols) {
        throw std::invalid_argument("Dimensiones incompatibles para la suma");
    }

    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        result.data[i] = data[i] + other.data[i];
    }
    return result;
}

// matrix multiplication
Matrix Matrix::dot(const Matrix& other) const {
    if (cols != other.rows) {
        throw std::invalid_argument("Dimensiones incompatibles para multiplicacion");
    }

    Matrix result(rows, other.cols);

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

// relu: max(0, x)
Matrix Matrix::relu() const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows* cols; ++i) {
        result.data[i] = data[i] > 0 ? data[i] : 0.0;
    }
    return result;
}

// relu derivative: heavy side func
Matrix Matrix::relu_derivative() const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows* cols; ++i) {
        result.data[i] = data[i] > 0 ? 1.0 : 0.0;
    }
    return result;
}

// sigmoid: 1 / (1 + exp(-x)) aplasta el reusltado y contenerlo en la region (0,1). BIYECTIVA!
Matrix Matrix::sigmoid() const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        result.data[i] = 1.0 / (1.0 + std::exp(-data[i]));
    }
    return result;
}

// sigmoid derivative: f'(x) = f(x) * (1 - f(x))
Matrix Matrix::sigmoid_derivative() const {
    Matrix result(rows, cols);
    for (int i = 0; i < rows * cols; ++i) {
        double s = 1.0 / (1.0 + std::exp(-data[i]));
        result.data[i] = s * (1.0 - s);
    }
    return result;
}