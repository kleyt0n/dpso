#include "cec17_func.cpp"

extern "C" void evaluate(int function, int count, double *points, double *values) {
    cec17_test_func(points, values, 30, count, function);
}

extern "C" void set_data(const char *path) {
    cec17_set_input_data_dir(path);
}
