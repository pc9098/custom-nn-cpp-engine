#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <vector>
#include <iostream>

class Matrix {
public:
    int rows;
    int cols;
    std::vector<double> data;

    // Constructores
    Matrix(int r, int c);
    Matrix(int r, int c, bool randomize);

    // Operadores varios
    void print() const;
    Matrix transpose() const;
    Matrix add(const Matrix& other) const;
    Matrix dot(const Matrix& other) const;

    // Funciones de activacion
    Matrix relu() const;
    Matrix relu_derivative() const;
    Matrix sigmoid() const;
    Matrix sigmoid_derivative() const;
};

#endif