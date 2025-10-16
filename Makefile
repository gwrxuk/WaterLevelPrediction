# Makefile for Water Level Prediction Linear Regression Project

# Compiler and flags
CC = gcc
CFLAGS = -Wall -Wextra -std=c99 -O2 -g
LDFLAGS = -lm

# Target executable
TARGET = water_level_predictor

# Source files
SOURCES = main.c linear_regression.c

# Object files
OBJECTS = $(SOURCES:.c=.o)

# Default target
all: $(TARGET)

# Build the main executable
$(TARGET): $(OBJECTS)
	$(CC) $(OBJECTS) -o $(TARGET) $(LDFLAGS)

# Compile source files to object files
%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# Clean build artifacts
clean:
	rm -f $(OBJECTS) $(TARGET) trained_model.csv plot_data.csv *.png

# Run the program
run: $(TARGET)
	./$(TARGET)

# Run with visualizations (generates plot_data.csv)
run-viz: $(TARGET)
	./$(TARGET)

# Generate advanced Python plots (requires Python with matplotlib, seaborn, pandas, scipy)
plots: run-viz
	@if command -v python3 >/dev/null 2>&1; then \
		python3 -c "import matplotlib, seaborn, pandas, scipy" 2>/dev/null || \
		(echo "Error: Required Python packages not found. Install with:" && \
		 echo "pip3 install matplotlib seaborn pandas scipy" && exit 1); \
		python3 advanced_plots.py; \
	else \
		echo "Error: Python3 not found. Please install Python3 to generate advanced plots."; \
	fi

# Debug build
debug: CFLAGS += -DDEBUG -g3
debug: $(TARGET)

# Install (copy to /usr/local/bin)
install: $(TARGET)
	sudo cp $(TARGET) /usr/local/bin/

# Uninstall
uninstall:
	sudo rm -f /usr/local/bin/$(TARGET)

# Check for memory leaks with valgrind (if available)
memcheck: $(TARGET)
	valgrind --leak-check=full --show-leak-kinds=all ./$(TARGET)

# Help target
help:
	@echo "Available targets:"
	@echo "  all       - Build the project (default)"
	@echo "  clean     - Remove build artifacts and generated files"
	@echo "  run       - Build and run the program"
	@echo "  run-viz   - Run with ASCII visualizations (generates plot_data.csv)"
	@echo "  plots     - Generate advanced Python plots (requires Python packages)"
	@echo "  debug     - Build with debug symbols"
	@echo "  install   - Install to /usr/local/bin"
	@echo "  uninstall - Remove from /usr/local/bin"
	@echo "  memcheck  - Run with valgrind memory checker"
	@echo "  help      - Show this help message"
	@echo ""
	@echo "Visualization options:"
	@echo "  - ASCII plots: Built into the C program"
	@echo "  - Advanced plots: Requires Python3 with matplotlib, seaborn, pandas, scipy"
	@echo "  - Install Python packages: pip3 install matplotlib seaborn pandas scipy"

# Phony targets
.PHONY: all clean run run-viz plots debug install uninstall memcheck help
