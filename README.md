# Water Level Prediction using Linear Regression

This project implements a linear regression model in C language to predict water levels based on environmental factors such as temperature, humidity, atmospheric pressure, and rainfall.

## Features

- **Multiple Linear Regression**: Uses gradient descent algorithm to train the model
- **Feature Normalization**: Automatically normalizes input features for better convergence
- **Model Persistence**: Save and load trained models
- **Interactive Prediction**: Command-line interface for making predictions
- **Performance Metrics**: Calculates R-squared and Mean Squared Error
- **Sample Dataset**: Includes realistic water level data for testing
- **ASCII Visualizations**: Built-in terminal-based plots for training progress, predictions, and residuals
- **Advanced Python Plots**: Professional matplotlib-based visualizations with correlation heatmaps and distribution plots

## Project Structure

```
├── linear_regression.h    # Header file with data structures and function declarations
├── linear_regression.c    # Implementation of linear regression algorithms
├── main.c                # Main program with training and prediction interface
├── water_level_data.csv  # Sample training dataset
├── advanced_plots.py     # Python script for advanced visualizations
├── Makefile             # Build configuration
└── README.md            # This file
```

## Data Format

The CSV file should contain the following columns:
- `temperature`: Temperature in Celsius
- `humidity`: Humidity percentage (0-100)
- `pressure`: Atmospheric pressure in hPa
- `rainfall`: Rainfall amount in mm
- `water_level`: Target variable - water level in meters

## Building and Running

### Prerequisites
- GCC compiler
- Make utility
- Math library (usually included with standard C library)

### For Advanced Visualizations
- Python 3.x
- Required Python packages: `matplotlib`, `seaborn`, `pandas`, `scipy`
- Install with: `pip3 install matplotlib seaborn pandas scipy`

### Build the project
```bash
make
```

### Run the program
```bash
make run
```

### Run with ASCII visualizations
```bash
make run-viz
```

### Generate advanced Python plots
```bash
make plots
```

### Clean build artifacts
```bash
make clean
```

### Debug build
```bash
make debug
```

## Usage

1. **Training**: The program automatically loads data from `water_level_data.csv` and trains the model using gradient descent.

2. **Model Evaluation**: After training, the program displays:
   - Final model parameters (coefficients)
   - Mean Squared Error (MSE)
   - R-squared value

3. **Sample Predictions**: Shows predictions vs actual values for the first 5 training samples.

4. **Interactive Mode**: Allows you to input environmental conditions and get water level predictions.

5. **Visualizations**: The program generates several types of visualizations:
   - **ASCII Plots**: Built-in terminal-based plots showing training progress, predictions vs actual, and residual analysis
   - **Feature Correlation Matrix**: Shows relationships between different environmental factors
   - **Python Plots**: Advanced matplotlib-based visualizations with professional charts and graphs

## Algorithm Details

### Linear Regression Model
The model predicts water level using the equation:
```
water_level = θ₀ + θ₁×temperature + θ₂×humidity + θ₃×pressure + θ₄×rainfall
```

Where:
- θ₀: Intercept term
- θ₁-θ₄: Feature coefficients

### Gradient Descent
The algorithm minimizes the Mean Squared Error cost function using gradient descent:
- Learning rate: 0.01 (adjustable)
- Iterations: 1000 (adjustable)
- Feature normalization for better convergence

## Model Performance

The trained model performance is evaluated using:
- **Mean Squared Error (MSE)**: Average squared difference between predicted and actual values
- **R-squared**: Proportion of variance explained by the model (0-1, higher is better)

## Customization

### Adding More Features
1. Modify the `WaterLevelData` structure in `linear_regression.h`
2. Update the prediction function to include new features
3. Adjust the gradient descent function for the new parameters

### Tuning Hyperparameters
- Learning rate: Adjust `learning_rate` in `main.c`
- Iterations: Modify `iterations` in `main.c`
- Regularization: Add L1/L2 regularization terms to the cost function

### Using Your Own Data
1. Prepare a CSV file with the same format as `water_level_data.csv`
2. Update the filename in `main.c` or modify `load_data_from_file()` call

## Example Output

```
=== Water Level Prediction using Linear Regression ===

Loading training data...
Loaded 30 samples from water_level_data.csv

Normalizing features...

Training the model...
Starting gradient descent...
Learning rate: 0.0100, Iterations: 1000
Iteration 100: Cost = 0.123456
...
Iteration 1000: Cost = 0.045678
Gradient descent completed.

Final Model Parameters:
Intercept (theta0): 2.456789
Temperature coefficient (theta1): 0.123456
Humidity coefficient (theta2): 0.234567
Pressure coefficient (theta3): -0.345678
Rainfall coefficient (theta4): 0.456789

Model Performance:
Final Cost (MSE): 0.045678
R-squared: 0.8234 (82.34%)

=== Sample Predictions ===
Sample  Actual  Predicted  Error
------  ------  ---------  -----
1       2.10    2.08       0.020
2       2.80    2.75       0.050
...
```

