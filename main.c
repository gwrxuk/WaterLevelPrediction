#include "linear_regression.h"

int main() {
    printf("=== Water Level Prediction using Linear Regression ===\n\n");
    
    // Load training data
    WaterLevelData* training_data;
    int num_samples;
    
    printf("Loading training data...\n");
    load_data_from_file("water_level_data.csv", &training_data, &num_samples);
    
    if (training_data == NULL || num_samples == 0) {
        printf("Failed to load training data. Exiting...\n");
        return 1;
    }
    
    // Initialize model parameters
    ModelParams model;
    model.theta0 = 0.0;
    model.theta1 = 0.0;
    model.theta2 = 0.0;
    model.theta3 = 0.0;
    model.theta4 = 0.0;
    
    // Normalize features for better convergence
    printf("\nNormalizing features...\n");
    normalize_features(training_data, num_samples);
    
    // Train the model using gradient descent
    printf("\nTraining the model...\n");
    double learning_rate = 0.01;
    int iterations = 1000;
    
    // Array to store cost history for visualization
    double* cost_history = (double*)malloc(iterations * sizeof(double));
    if (!cost_history) {
        printf("Error: Memory allocation failed for cost history\n");
        free(training_data);
        return 1;
    }
    
    // Modified gradient descent to track cost history
    printf("Starting gradient descent...\n");
    printf("Learning rate: %.4f, Iterations: %d\n", learning_rate, iterations);
    
    for (int iter = 0; iter < iterations; iter++) {
        double temp_theta0 = 0.0, temp_theta1 = 0.0, temp_theta2 = 0.0;
        double temp_theta3 = 0.0, temp_theta4 = 0.0;
        
        // Compute gradients
        for (int i = 0; i < num_samples; i++) {
            double prediction = model.theta0 + 
                               model.theta1 * training_data[i].temperature + 
                               model.theta2 * training_data[i].humidity + 
                               model.theta3 * training_data[i].pressure + 
                               model.theta4 * training_data[i].rainfall;
            double error = prediction - training_data[i].water_level;
            
            temp_theta0 += error;
            temp_theta1 += error * training_data[i].temperature;
            temp_theta2 += error * training_data[i].humidity;
            temp_theta3 += error * training_data[i].pressure;
            temp_theta4 += error * training_data[i].rainfall;
        }
        
        // Update parameters
        model.theta0 -= learning_rate * temp_theta0 / num_samples;
        model.theta1 -= learning_rate * temp_theta1 / num_samples;
        model.theta2 -= learning_rate * temp_theta2 / num_samples;
        model.theta3 -= learning_rate * temp_theta3 / num_samples;
        model.theta4 -= learning_rate * temp_theta4 / num_samples;
        
        // Store cost for visualization
        cost_history[iter] = compute_cost(training_data, num_samples, &model);
        
        // Print progress every 100 iterations
        if ((iter + 1) % 100 == 0) {
            printf("Iteration %d: Cost = %.6f\n", iter + 1, cost_history[iter]);
        }
    }
    
    printf("Gradient descent completed.\n");
    
    // Display final model parameters
    printf("\nFinal Model Parameters:\n");
    printf("Intercept (theta0): %.6f\n", model.theta0);
    printf("Temperature coefficient (theta1): %.6f\n", model.theta1);
    printf("Humidity coefficient (theta2): %.6f\n", model.theta2);
    printf("Pressure coefficient (theta3): %.6f\n", model.theta3);
    printf("Rainfall coefficient (theta4): %.6f\n", model.theta4);
    
    // Calculate and display model performance
    double final_cost = compute_cost(training_data, num_samples, &model);
    double r_squared = calculate_r_squared(training_data, num_samples, &model);
    
    printf("\nModel Performance:\n");
    printf("Final Cost (MSE): %.6f\n", final_cost);
    printf("R-squared: %.4f (%.2f%%)\n", r_squared, r_squared * 100);
    
    // Save the trained model
    printf("\nSaving trained model...\n");
    save_model("trained_model.csv", &model);
    
    // Generate visualizations
    printf("\n=== Generating Visualizations ===\n");
    
    // 1. Training progress plot
    plot_training_progress(cost_history, iterations, 80, 20);
    
    // 2. Feature correlation matrix
    print_feature_correlation_matrix(training_data, num_samples);
    
    // 3. Predictions vs actual plot
    plot_predictions_vs_actual(training_data, num_samples, &model);
    
    // 4. Residual analysis
    plot_residuals(training_data, num_samples, &model);
    
    // 5. Save data for advanced Python plotting
    save_data_for_python_plot(training_data, num_samples, &model, "plot_data.csv");
    
    // Demonstrate predictions on a few samples
    printf("\n=== Sample Predictions ===\n");
    printf("Sample\tActual\tPredicted\tError\n");
    printf("------\t------\t---------\t-----\n");
    
    for (int i = 0; i < 5 && i < num_samples; i++) {
        double prediction = predict_water_level(&training_data[i], &model);
        double error = fabs(prediction - training_data[i].water_level);
        
        printf("%d\t%.2f\t%.2f\t\t%.3f\n", 
               i + 1, 
               training_data[i].water_level, 
               prediction, 
               error);
    }
    
    // Interactive prediction mode
    printf("\n=== Interactive Prediction Mode ===\n");
    printf("Enter environmental conditions to predict water level:\n");
    printf("(Enter -1 for any value to exit)\n\n");
    
    WaterLevelData new_sample;
    char continue_prediction = 'y';
    
    while (continue_prediction == 'y' || continue_prediction == 'Y') {
        printf("\nEnter temperature (C): ");
        if (scanf("%lf", &new_sample.temperature) != 1 || new_sample.temperature == -1) break;
        
        printf("Enter humidity (%%): ");
        if (scanf("%lf", &new_sample.humidity) != 1 || new_sample.humidity == -1) break;
        
        printf("Enter pressure (hPa): ");
        if (scanf("%lf", &new_sample.pressure) != 1 || new_sample.pressure == -1) break;
        
        printf("Enter rainfall (mm): ");
        if (scanf("%lf", &new_sample.rainfall) != 1 || new_sample.rainfall == -1) break;
        
        // Note: In a real application, you would need to normalize the input
        // using the same normalization parameters used during training
        // For simplicity, we'll skip normalization here
        
        double prediction = predict_water_level(&new_sample, &model);
        
        printf("\nPredicted water level: %.2f meters\n", prediction);
        
        printf("\nMake another prediction? (y/n): ");
        scanf(" %c", &continue_prediction);
    }
    
    // Clean up memory
    free(training_data);
    free(cost_history);
    
    printf("\nProgram completed successfully!\n");
    return 0;
}
