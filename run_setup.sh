#!/bin/bash

# Configuration
WEIGHTS_FILE="model-weights/resnet50_se_best.pt"
DATA_ROOT="images"
OUTPUT_DIR="backend/training_output"

echo "Checking for existing model weights at $WEIGHTS_FILE..."

if [ -f "$WEIGHTS_FILE" ]; then
    echo "Model weights found. Skipping training."
else
    echo "Model weights not found. Starting training..."

    # Ensure dependencies are installed
    cd backend
    pip install -r requirements.txt

    # Run training
    # Note: Using small epochs/batch size as a default placeholder;
    # user can modify this script for full training.
    PYTHONPATH=. python3 -m training.train \
        --data-root ../$DATA_ROOT \
        --output-dir ./training_output \
        --epochs 5 \
        --freeze-backbone-epochs 2 \
        --batch-size 32 \
        --num-workers 0

    # Check if training succeeded and copy the model
    if [ -f "training_output/resnet50_se_best.pt" ]; then
        echo "Training complete. Copying model to $WEIGHTS_FILE..."
        mkdir -p ../model-weights
        cp training_output/resnet50_se_best.pt ../$WEIGHTS_FILE
    else
        echo "Training failed or did not produce resnet50_se_best.pt"
        exit 1
    fi

    cd ..
fi

echo "Ready to run the application."
