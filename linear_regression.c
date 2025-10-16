#include "linear_regression.h"

// Predict water level using the linear regression model
double predict_water_level(const WaterLevelData* data, const ModelParams* params) {
    return params->theta0 + 
           params->theta1 * data->temperature + 
           params->theta2 * data->humidity + 
           params->theta3 * data->pressure + 
           params->theta4 * data->rainfall;
}

// Compute the mean squared error cost function
double compute_cost(const WaterLevelData* data, int num_samples, const ModelParams* params) {
    double total_cost = 0.0;
    
    for (int i = 0; i < num_samples; i++) {
        double prediction = predict_water_level(&data[i], params);
        double error = prediction - data[i].water_level;
        total_cost += error * error;
    }
    
    return total_cost / (2.0 * num_samples);
}

// Perform gradient descent to optimize model parameters
void gradient_descent(WaterLevelData* data, int num_samples, ModelParams* params, 
                     double learning_rate, int iterations) {
    
    printf("Starting gradient descent...\n");
    printf("Learning rate: %.4f, Iterations: %d\n", learning_rate, iterations);
    
    for (int iter = 0; iter < iterations; iter++) {
        double temp_theta0 = 0.0, temp_theta1 = 0.0, temp_theta2 = 0.0;
        double temp_theta3 = 0.0, temp_theta4 = 0.0;
        
        // Compute gradients
        for (int i = 0; i < num_samples; i++) {
            double prediction = predict_water_level(&data[i], params);
            double error = prediction - data[i].water_level;
            
            temp_theta0 += error;
            temp_theta1 += error * data[i].temperature;
            temp_theta2 += error * data[i].humidity;
            temp_theta3 += error * data[i].pressure;
            temp_theta4 += error * data[i].rainfall;
        }
        
        // Update parameters
        params->theta0 -= learning_rate * temp_theta0 / num_samples;
        params->theta1 -= learning_rate * temp_theta1 / num_samples;
        params->theta2 -= learning_rate * temp_theta2 / num_samples;
        params->theta3 -= learning_rate * temp_theta3 / num_samples;
        params->theta4 -= learning_rate * temp_theta4 / num_samples;
        
        // Print progress every 100 iterations
        if ((iter + 1) % 100 == 0) {
            double cost = compute_cost(data, num_samples, params);
            printf("Iteration %d: Cost = %.6f\n", iter + 1, cost);
        }
    }
    
    printf("Gradient descent completed.\n");
}

// Normalize features to improve convergence
void normalize_features(WaterLevelData* data, int num_samples) {
    if (num_samples <= 0) return;
    
    // Calculate means
    double temp_mean = 0.0, humidity_mean = 0.0, pressure_mean = 0.0, rainfall_mean = 0.0;
    
    for (int i = 0; i < num_samples; i++) {
        temp_mean += data[i].temperature;
        humidity_mean += data[i].humidity;
        pressure_mean += data[i].pressure;
        rainfall_mean += data[i].rainfall;
    }
    
    temp_mean /= num_samples;
    humidity_mean /= num_samples;
    pressure_mean /= num_samples;
    rainfall_mean /= num_samples;
    
    // Calculate standard deviations
    double temp_std = 0.0, humidity_std = 0.0, pressure_std = 0.0, rainfall_std = 0.0;
    
    for (int i = 0; i < num_samples; i++) {
        temp_std += pow(data[i].temperature - temp_mean, 2);
        humidity_std += pow(data[i].humidity - humidity_mean, 2);
        pressure_std += pow(data[i].pressure - pressure_mean, 2);
        rainfall_std += pow(data[i].rainfall - rainfall_mean, 2);
    }
    
    temp_std = sqrt(temp_std / num_samples);
    humidity_std = sqrt(humidity_std / num_samples);
    pressure_std = sqrt(pressure_std / num_samples);
    rainfall_std = sqrt(rainfall_std / num_samples);
    
    // Normalize features
    for (int i = 0; i < num_samples; i++) {
        data[i].temperature = (data[i].temperature - temp_mean) / temp_std;
        data[i].humidity = (data[i].humidity - humidity_mean) / humidity_std;
        data[i].pressure = (data[i].pressure - pressure_mean) / pressure_std;
        data[i].rainfall = (data[i].rainfall - rainfall_mean) / rainfall_std;
    }
}

// Load data from CSV file
void load_data_from_file(const char* filename, WaterLevelData** data, int* num_samples) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: Could not open file %s\n", filename);
        *data = NULL;
        *num_samples = 0;
        return;
    }
    
    // Count lines
    int lines = 0;
    char buffer[1024];
    while (fgets(buffer, sizeof(buffer), file)) {
        lines++;
    }
    
    // Subtract 1 for header line
    *num_samples = lines - 1;
    
    // Allocate memory
    *data = (WaterLevelData*)malloc(*num_samples * sizeof(WaterLevelData));
    if (!*data) {
        printf("Error: Memory allocation failed\n");
        fclose(file);
        return;
    }
    
    // Reset file pointer
    rewind(file);
    
    // Skip header line
    fgets(buffer, sizeof(buffer), file);
    
    // Read data
    int index = 0;
    while (fgets(buffer, sizeof(buffer), file) && index < *num_samples) {
        sscanf(buffer, "%lf,%lf,%lf,%lf,%lf",
               &(*data)[index].temperature,
               &(*data)[index].humidity,
               &(*data)[index].pressure,
               &(*data)[index].rainfall,
               &(*data)[index].water_level);
        index++;
    }
    
    fclose(file);
    printf("Loaded %d samples from %s\n", *num_samples, filename);
}

// Save trained model to file
void save_model(const char* filename, const ModelParams* params) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        printf("Error: Could not create file %s\n", filename);
        return;
    }
    
    fprintf(file, "theta0,theta1,theta2,theta3,theta4\n");
    fprintf(file, "%.6f,%.6f,%.6f,%.6f,%.6f\n",
            params->theta0, params->theta1, params->theta2, params->theta3, params->theta4);
    
    fclose(file);
    printf("Model saved to %s\n", filename);
}

// Load trained model from file
void load_model(const char* filename, ModelParams* params) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: Could not open file %s\n", filename);
        return;
    }
    
    char buffer[1024];
    fgets(buffer, sizeof(buffer), file); // Skip header
    
    if (fgets(buffer, sizeof(buffer), file)) {
        sscanf(buffer, "%lf,%lf,%lf,%lf,%lf",
               &params->theta0, &params->theta1, &params->theta2, 
               &params->theta3, &params->theta4);
        printf("Model loaded from %s\n", filename);
    }
    
    fclose(file);
}

// Calculate R-squared (coefficient of determination)
double calculate_r_squared(const WaterLevelData* data, int num_samples, const ModelParams* params) {
    double mean_actual = 0.0;
    
    // Calculate mean of actual values
    for (int i = 0; i < num_samples; i++) {
        mean_actual += data[i].water_level;
    }
    mean_actual /= num_samples;
    
    double ss_tot = 0.0;  // Total sum of squares
    double ss_res = 0.0;  // Residual sum of squares
    
    for (int i = 0; i < num_samples; i++) {
        double prediction = predict_water_level(&data[i], params);
        double actual = data[i].water_level;
        
        ss_tot += pow(actual - mean_actual, 2);
        ss_res += pow(actual - prediction, 2);
    }
    
    return 1.0 - (ss_res / ss_tot);
}

// Plot training progress using ASCII characters
void plot_training_progress(double* costs, int num_iterations, int plot_width, int plot_height) {
    if (costs == NULL || num_iterations <= 0) return;
    
    printf("\n=== Training Progress Visualization ===\n");
    
    // Find min and max costs for scaling
    double min_cost = costs[0];
    double max_cost = costs[0];
    
    for (int i = 1; i < num_iterations; i++) {
        if (costs[i] < min_cost) min_cost = costs[i];
        if (costs[i] > max_cost) max_cost = costs[i];
    }
    
    // Add small margin
    double range = max_cost - min_cost;
    if (range == 0) range = 1.0;
    double margin = range * 0.1;
    min_cost -= margin;
    max_cost += margin;
    
    printf("Cost Range: %.6f to %.6f\n", min_cost, max_cost);
    printf("Y-axis: Cost, X-axis: Iterations\n\n");
    
    // Create plot grid
    char plot[plot_height][plot_width + 1];
    
    // Initialize plot with spaces
    for (int row = 0; row < plot_height; row++) {
        for (int col = 0; col < plot_width; col++) {
            plot[row][col] = ' ';
        }
        plot[row][plot_width] = '\0';
    }
    
    // Add axes
    for (int col = 0; col < plot_width; col++) {
        plot[plot_height - 1][col] = '-'; // X-axis
    }
    for (int row = 0; row < plot_height; row++) {
        plot[row][0] = '|'; // Y-axis
    }
    plot[plot_height - 1][0] = '+'; // Origin
    
    // Plot the cost curve
    for (int i = 0; i < num_iterations; i++) {
        int x = (i * plot_width) / num_iterations;
        int y = plot_height - 1 - (int)((costs[i] - min_cost) * (plot_height - 2) / (max_cost - min_cost));
        
        if (x >= 0 && x < plot_width && y >= 0 && y < plot_height) {
            plot[y][x] = '*';
        }
    }
    
    // Print the plot
    for (int row = 0; row < plot_height; row++) {
        printf("%.3f |", max_cost - (row * (max_cost - min_cost) / (plot_height - 1)));
        for (int col = 0; col < plot_width; col++) {
            printf("%c", plot[row][col]);
        }
        printf("\n");
    }
    
    // Print X-axis labels
    printf("     +");
    for (int col = 0; col < plot_width; col++) {
        printf("-");
    }
    printf("\n     0");
    for (int i = 1; i <= 5; i++) {
        int pos = (i * plot_width) / 5;
        printf("%*d", pos - (i > 1 ? 2 : 1), (i * num_iterations) / 5);
    }
    printf("\n\n");
}

// Plot predictions vs actual values
void plot_predictions_vs_actual(const WaterLevelData* data, int num_samples, const ModelParams* params) {
    if (data == NULL || num_samples <= 0) return;
    
    printf("\n=== Predictions vs Actual Values ===\n");
    
    // Find min and max values for scaling
    double min_val = data[0].water_level;
    double max_val = data[0].water_level;
    
    for (int i = 0; i < num_samples; i++) {
        double prediction = predict_water_level(&data[i], params);
        if (prediction < min_val) min_val = prediction;
        if (prediction > max_val) max_val = prediction;
        if (data[i].water_level < min_val) min_val = data[i].water_level;
        if (data[i].water_level > max_val) max_val = data[i].water_level;
    }
    
    double range = max_val - min_val;
    if (range == 0) range = 1.0;
    double margin = range * 0.1;
    min_val -= margin;
    max_val += margin;
    
    const int plot_size = 50;
    char plot[plot_size][plot_size + 1];
    
    // Initialize plot
    for (int row = 0; row < plot_size; row++) {
        for (int col = 0; col < plot_size; col++) {
            plot[row][col] = ' ';
        }
        plot[row][plot_size] = '\0';
    }
    
    // Add axes and perfect prediction line
    for (int i = 0; i < plot_size; i++) {
        plot[i][i] = '.'; // Perfect prediction line
        plot[i][0] = '|';
        plot[plot_size - 1][i] = '-';
    }
    plot[plot_size - 1][0] = '+';
    
    // Plot actual vs predicted points
    for (int i = 0; i < num_samples; i++) {
        double actual = data[i].water_level;
        double prediction = predict_water_level(&data[i], params);
        
        int x = (int)((actual - min_val) * (plot_size - 1) / (max_val - min_val));
        int y = plot_size - 1 - (int)((prediction - min_val) * (plot_size - 1) / (max_val - min_val));
        
        if (x >= 0 && x < plot_size && y >= 0 && y < plot_size) {
            plot[y][x] = '*';
        }
    }
    
    // Print plot
    printf("Scale: %.2f to %.2f\n", min_val, max_val);
    printf("Y-axis: Predicted, X-axis: Actual\n");
    printf("'.' = Perfect prediction line, '*' = Data points\n\n");
    
    for (int row = 0; row < plot_size; row++) {
        printf("%.2f |", max_val - (row * (max_val - min_val) / (plot_size - 1)));
        for (int col = 0; col < plot_size; col++) {
            printf("%c", plot[row][col]);
        }
        printf("\n");
    }
    
    printf("     +");
    for (int col = 0; col < plot_size; col++) {
        printf("-");
    }
    printf("\n     0");
    for (int i = 1; i <= 5; i++) {
        int pos = (i * plot_size) / 5;
        printf("%*.1f", pos - (i > 1 ? 3 : 1), min_val + (i * (max_val - min_val) / 5));
    }
    printf("\n\n");
}

// Plot residuals (errors)
void plot_residuals(const WaterLevelData* data, int num_samples, const ModelParams* params) {
    if (data == NULL || num_samples <= 0) return;
    
    printf("\n=== Residual Analysis ===\n");
    
    // Calculate residuals
    double residuals[num_samples];
    double min_residual = 0, max_residual = 0;
    
    for (int i = 0; i < num_samples; i++) {
        double prediction = predict_water_level(&data[i], params);
        residuals[i] = data[i].water_level - prediction;
        
        if (i == 0 || residuals[i] < min_residual) min_residual = residuals[i];
        if (i == 0 || residuals[i] > max_residual) max_residual = residuals[i];
    }
    
    double range = max_residual - min_residual;
    if (range == 0) range = 1.0;
    double margin = range * 0.1;
    min_residual -= margin;
    max_residual += margin;
    
    const int plot_width = 60;
    const int plot_height = 20;
    char plot[plot_height][plot_width + 1];
    
    // Initialize plot
    for (int row = 0; row < plot_height; row++) {
        for (int col = 0; col < plot_width; col++) {
            plot[row][col] = ' ';
        }
        plot[row][plot_width] = '\0';
    }
    
    // Add zero line and axes
    int zero_line = plot_height - 1 - (int)((0 - min_residual) * (plot_height - 2) / (max_residual - min_residual));
    for (int col = 0; col < plot_width; col++) {
        if (zero_line >= 0 && zero_line < plot_height) {
            plot[zero_line][col] = '-';
        }
        plot[plot_height - 1][col] = '-'; // X-axis
    }
    for (int row = 0; row < plot_height; row++) {
        plot[row][0] = '|';
    }
    plot[plot_height - 1][0] = '+';
    
    // Plot residuals
    for (int i = 0; i < num_samples; i++) {
        int x = (i * plot_width) / num_samples;
        int y = plot_height - 1 - (int)((residuals[i] - min_residual) * (plot_height - 2) / (max_residual - min_residual));
        
        if (x >= 0 && x < plot_width && y >= 0 && y < plot_height) {
            plot[y][x] = '*';
        }
    }
    
    // Print plot
    printf("Residual Range: %.4f to %.4f\n", min_residual, max_residual);
    printf("Y-axis: Residuals, X-axis: Sample Index\n");
    printf("'-' = Zero line, '*' = Residuals\n\n");
    
    for (int row = 0; row < plot_height; row++) {
        printf("%.4f |", max_residual - (row * (max_residual - min_residual) / (plot_height - 1)));
        for (int col = 0; col < plot_width; col++) {
            printf("%c", plot[row][col]);
        }
        printf("\n");
    }
    
    printf("     +");
    for (int col = 0; col < plot_width; col++) {
        printf("-");
    }
    printf("\n     0");
    for (int i = 1; i <= 5; i++) {
        int pos = (i * plot_width) / 5;
        printf("%*d", pos - (i > 1 ? 2 : 1), (i * num_samples) / 5);
    }
    printf("\n\n");
}

// Save data for Python plotting
void save_data_for_python_plot(const WaterLevelData* data, int num_samples, const ModelParams* params, const char* filename) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        printf("Error: Could not create file %s\n", filename);
        return;
    }
    
    fprintf(file, "sample_index,temperature,humidity,pressure,rainfall,actual_water_level,predicted_water_level,residual\n");
    
    for (int i = 0; i < num_samples; i++) {
        double prediction = predict_water_level(&data[i], params);
        double residual = data[i].water_level - prediction;
        
        fprintf(file, "%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                i + 1,
                data[i].temperature,
                data[i].humidity,
                data[i].pressure,
                data[i].rainfall,
                data[i].water_level,
                prediction,
                residual);
    }
    
    fclose(file);
    printf("Data saved for Python plotting: %s\n", filename);
}

// Print feature correlation matrix
void print_feature_correlation_matrix(const WaterLevelData* data, int num_samples) {
    if (data == NULL || num_samples <= 0) return;
    
    printf("\n=== Feature Correlation Matrix ===\n");
    
    // Calculate means
    double temp_mean = 0, humidity_mean = 0, pressure_mean = 0, rainfall_mean = 0, water_mean = 0;
    
    for (int i = 0; i < num_samples; i++) {
        temp_mean += data[i].temperature;
        humidity_mean += data[i].humidity;
        pressure_mean += data[i].pressure;
        rainfall_mean += data[i].rainfall;
        water_mean += data[i].water_level;
    }
    
    temp_mean /= num_samples;
    humidity_mean /= num_samples;
    pressure_mean /= num_samples;
    rainfall_mean /= num_samples;
    water_mean /= num_samples;
    
    // Calculate correlations
    double corr[5][5];
    char* features[] = {"Temp", "Humidity", "Pressure", "Rainfall", "Water Level"};
    
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            double sum_xy = 0, sum_x2 = 0, sum_y2 = 0;
            
            for (int k = 0; k < num_samples; k++) {
                double x, y;
                
                // Get feature values
                switch (i) {
                    case 0: x = data[k].temperature; break;
                    case 1: x = data[k].humidity; break;
                    case 2: x = data[k].pressure; break;
                    case 3: x = data[k].rainfall; break;
                    case 4: x = data[k].water_level; break;
                }
                
                switch (j) {
                    case 0: y = data[k].temperature; break;
                    case 1: y = data[k].humidity; break;
                    case 2: y = data[k].pressure; break;
                    case 3: y = data[k].rainfall; break;
                    case 4: y = data[k].water_level; break;
                }
                
                sum_xy += (x - (i == 0 ? temp_mean : i == 1 ? humidity_mean : i == 2 ? pressure_mean : i == 3 ? rainfall_mean : water_mean)) *
                         (y - (j == 0 ? temp_mean : j == 1 ? humidity_mean : j == 2 ? pressure_mean : j == 3 ? rainfall_mean : water_mean));
                sum_x2 += pow(x - (i == 0 ? temp_mean : i == 1 ? humidity_mean : i == 2 ? pressure_mean : i == 3 ? rainfall_mean : water_mean), 2);
                sum_y2 += pow(y - (j == 0 ? temp_mean : j == 1 ? humidity_mean : j == 2 ? pressure_mean : j == 3 ? rainfall_mean : water_mean), 2);
            }
            
            if (sum_x2 > 0 && sum_y2 > 0) {
                corr[i][j] = sum_xy / sqrt(sum_x2 * sum_y2);
            } else {
                corr[i][j] = 1.0;
            }
        }
    }
    
    // Print correlation matrix
    printf("       ");
    for (int j = 0; j < 5; j++) {
        printf("%8s", features[j]);
    }
    printf("\n");
    
    for (int i = 0; i < 5; i++) {
        printf("%7s ", features[i]);
        for (int j = 0; j < 5; j++) {
            printf("%8.3f", corr[i][j]);
        }
        printf("\n");
    }
    printf("\n");
}
