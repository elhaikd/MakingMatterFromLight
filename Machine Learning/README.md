# Timepix3 Multi-Task CNN Reconstruction

This directory contains a PyTorch Convolutional Neural Network (CNN) pipeline trained on Timepix3 $256 \times 256$ pixel matrices to perform joint particle classification and parameter regression. The scripts have been written with Gemini AI.

## Features
- **Binary Classification:** Charged leptons ($e^\pm$) vs photons ($\gamma$).
- **Multi-Task Regression:** Simultaneous prediction of kinetic energy $E \in [1, 250]$ MeV and incident angle $\theta \in [1^\circ, 89^\circ]$.

##  File Structure
- `train_cnn_multitask.py`: Multi-Task CNN architecture and training loop.
- `predict_and_evaluate.py`: Test set evaluation and $2 \times 2$ confusion matrix plot.
- `verification_multitask.py`: Single `.npz` file inference pipeline.
- `visualize_4_filters.py`: Feature map extraction and interpretability tool (Conv1).

## Quick Start
```bash
# Generate the dataset
python dataset_generation.py

# Train the Multi-Task model
python train_cnn_multitask.py

# Evaluate on unseen test events
python predict_and_evaluate.py

# Test single file inference
python verification_multitask.py
