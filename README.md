# Deep Learning-Based Fracture Prediction in Welded Steel Moment Frames

**Stanford University | CS230: Deep Learning | Fall 2026**

## Project Overview

This study investigates deep learning architectures for predicting the occurrence, extent, and spatial distribution of fractured beam-to-column connections within individual floors of welded steel moment frame (WSMF) buildings.

The models leverage nonlinear response-history analysis results from 80 two-dimensional WSMF archetypes representative of Downtown San Francisco's tall building stock, encompassing six earthquake intensity levels and approximately 2.8 million floor-level samples.

## Neural Network Architectures

Three deep learning architectures are investigated:

- **BiGRU:** Bidirectional Gated Recurrent Unit network.
- **1D-CNN:** One-Dimensional Convolutional Neural Network.
- **Shared-MLP:** Shared-Weight Multilayer Perceptron.

Each architecture is trained independently using unweighted and weighted binary cross-entropy loss functions. An analytical probability adjustment is applied to the raw weighted model predictions to account for the systematic overprediction introduced by class weighting.

## Dataset Splitting Strategies

Two training–validation–test splitting strategies are investigated:

- **Random floor-based splitting:** Random assignment of individual floor-level samples.
- **Frame-based splitting (80/10/10%):** Independent assignment of building frames to evaluate model generalization to previously unseen structural configurations.

## Repository Contents

The repository contains the computational resources developed for this project, including:

- Data preprocessing and feature engineering algorithms.
- Processed datasets for model training and evaluation.
- Neural network implementations and training notebooks.
- Trained model inference packages.
- Model performance evaluation algorithms.
- Post-processing and visualization routines.

## Software Requirements

The models are implemented in Python using the following principal libraries:

- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- PyArrow

## Data Availability

Processed datasets used for model development and evaluation are provided in Parquet format. The complete underlying nonlinear response-history simulation database is not included in this repository.

## Main Findings

The probability-adjusted weighted BiGRU emerged as the preferred architecture based on its overall predictive performance. The results highlight the importance of capturing spatial dependencies across bays for connection-level fracture prediction and the greater challenge of generalizing to previously unseen building frames.

## Acknowledgments

This project was developed in the context of doctoral research in Structural and Earthquake Engineering at Stanford University, advised by Prof. Gregory G. Deierlein.