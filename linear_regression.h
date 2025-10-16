#ifndef LINEAR_REGRESSION_H
#define LINEAR_REGRESSION_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Structure to hold water level data point
typedef struct {
    double temperature;     // Temperature in Celsius
    double humidity;       // Humidity percentage
    double pressure;       // Atmospheric pressure in hPa
    double rainfall;       // Rainfall in mm
    double water_level;    // Water level in meters (target variable)
} WaterLevelData;

// Structure to hold model parameters
typedef struct {
    double theta0;         // Intercept
    double theta1;         // Temperature coefficient
    double theta2;         // Humidity coefficient
    double theta3;         // Pressure coefficient
    double theta4;         // Rainfall coefficient
} ModelParams;

// Function declarations
double predict_water_level(const WaterLevelData* data, const ModelParams* params);
double compute_cost(const WaterLevelData* data, int num_samples, const ModelParams* params);
void gradient_descent(WaterLevelData* data, int num_samples, ModelParams* params, double learning_rate, int iterations);
void normalize_features(WaterLevelData* data, int num_samples);
void load_data_from_file(const char* filename, WaterLevelData** data, int* num_samples);
void save_model(const char* filename, const ModelParams* params);
void load_model(const char* filename, ModelParams* params);
double calculate_r_squared(const WaterLevelData* data, int num_samples, const ModelParams* params);

// Visualization functions
void plot_training_progress(double* costs, int num_iterations, int plot_width, int plot_height);
void plot_predictions_vs_actual(const WaterLevelData* data, int num_samples, const ModelParams* params);
void plot_residuals(const WaterLevelData* data, int num_samples, const ModelParams* params);
void save_data_for_python_plot(const WaterLevelData* data, int num_samples, const ModelParams* params, const char* filename);
void print_feature_correlation_matrix(const WaterLevelData* data, int num_samples);

#endif
