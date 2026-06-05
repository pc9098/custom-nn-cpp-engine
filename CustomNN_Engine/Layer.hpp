#ifndef LAYER_HPP
#define LAYER_HPP

#include "Matrix.hpp"
#include <string>

class Layer {
public:
    Matrix weights;
    Matrix biases;
    
    Matrix last_input;  
    Matrix last_z;      
    Matrix last_a;      
    
    std::string activation; 

    Layer(int input_size, int output_size, std::string act_func);
    Matrix forward(const Matrix& input);
    Matrix backward(const Matrix& output_gradient, double learning_rate);
};

#endif