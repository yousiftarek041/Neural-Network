# Handwritten Character Recognition using Neural Networks

## 📌 Project Overview

This project implements a **Handwritten Character Recognition System** using Artificial Neural Networks (ANNs) with TensorFlow and Keras.

The main objective is to classify handwritten digits and letters into 47 different classes using the **EMNIST Balanced Dataset**.

The project focuses on building, training, evaluating, and improving neural network models while investigating different regularization techniques to reduce overfitting and improve generalization.

## 🎯 Project Objectives

- Load and preprocess the EMNIST Balanced dataset.
- Explore and visualize handwritten character images.
- Build a baseline Artificial Neural Network.
- Investigate and reduce overfitting.
- Compare different regularization techniques.
- Perform hyperparameter tuning using Random Search.
- Build and evaluate a final optimized model.
- Analyze predictions using classification metrics.
- Save trained models and training results for future use.

## 📊 Dataset

**Dataset:** EMNIST Balanced

The dataset contains handwritten digits and letters distributed across 47 classes.

| Property | Description |
|---|---|
| Dataset | EMNIST Balanced |
| Number of Classes | 47 |
| Image Dimensions | 28 × 28 |
| Pixels per Image | 784 |
| Image Type | Grayscale |
| Input Features | 784 |
| Output Classes | 47 |

Each image is represented by 784 pixel values, and each sample has a corresponding numerical label.

## 🛠️ Technologies and Libraries

The project uses the following Python libraries:

- **Python:** Main programming language.
- **TensorFlow:** Deep learning framework.
- **Keras:** Neural network development and training.
- **NumPy:** Numerical operations and array manipulation.
- **Pandas:** Dataset loading and data manipulation.
- **Matplotlib:** Data visualization and performance graphs.
- **Scikit-learn:** Data splitting and model evaluation.
- **TensorFlow Datasets:** Accessing EMNIST label information.
- **Pickle:** Saving training histories.

## ⚙️ Project Workflow

### 1. Data Loading

- Load training and testing CSV files using Pandas.
- Explore dataset dimensions and sample records.
- Identify the number of unique classes.

### 2. Data Preprocessing

- Separate image features and labels.
- Convert image values to `float32`.
- Convert labels to `int32`.
- Normalize pixel values from 0–255 to 0–1.
- Reshape images into 28 × 28 matrices.
- Transpose images to correct their orientation.
- Convert images back into 784-dimensional vectors.

### 3. Data Visualization and Exploration

- Display sample handwritten characters.
- Map numerical labels to their corresponding characters.
- Analyze class distribution.
- Inspect the number of samples in each class.

### 4. Train / Validation / Test Split

The original training dataset is divided into:

- **80% Training Data:** Used to train the neural network.
- **20% Validation Data:** Used to monitor model performance and tune the model.
- **Test Data:** Kept separate for final evaluation.

The split uses `random_state=42` and stratified sampling to maintain class distribution.

## 🧠 Model Architecture

The project experiments with five neural network configurations.

### 1. Baseline Model

A fully connected neural network consisting of:

| Layer | Units | Activation |
|---|---:|---|
| Input | 784 | — |
| Dense | 512 | ReLU |
| Dense | 256 | ReLU |
| Dense | 125 | ReLU |
| Dense | 64 | ReLU |
| Output | 47 | Softmax |

### 2. Dropout Model

The baseline architecture is enhanced by adding Dropout layers with a rate of 0.3 after the hidden Dense layers.

**Purpose:** Reduce overfitting by randomly deactivating neurons during training.

### 3. L2 Regularization Model

L2 regularization is applied to the hidden Dense layers using:

`L2 Regularization = 0.001`

**Purpose:** Penalize large weights and encourage simpler model behavior.

### 4. Combined Model (Dropout + L2)

Combines both regularization techniques:

- Dropout rate: 0.3
- L2 regularization: 0.001

**Purpose:** Investigate whether combining regularization techniques improves generalization.

### 5. Final Model

The final architecture uses Dropout with different rates:

| Layer | Units | Activation | Dropout |
|---|---:|---|---:|
| Input | 784 | — | — |
| Dense | 512 | ReLU | 0.3 |
| Dense | 256 | ReLU | 0.3 |
| Dense | 125 | ReLU | 0.2 |
| Dense | 64 | ReLU | — |
| Output | 47 | Softmax | — |

## 🔧 Model Training Configuration

The models use the following training configuration:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Maximum Epochs | 200 |
| Batch Size | 128 |
| Final Learning Rate | 0.0005 |

The final model also uses:

- **Early Stopping:** Monitors validation loss with a patience of 8 epochs.
- **ReduceLROnPlateau:** Reduces the learning rate when validation loss stops improving.
- **Restore Best Weights:** Restores the best weights based on validation loss.

## 🔍 Hyperparameter Tuning

Random Search is used to explore different hyperparameter combinations.

The search space includes:

**Optimizers:**
- Adam
- RMSprop
- SGD

**Learning Rates:**
- 0.001
- 0.0005
- 0.0001

**Batch Sizes:**
- 64
- 128
- 256

There are 27 possible combinations, from which 9 configurations are randomly selected for experimentation.

The best configuration is selected based on validation loss.

The final documented configuration is:

- Optimizer: Adam
- Learning Rate: 0.0005
- Batch Size: 128

## 📈 Experimental Results

The following table summarizes the performance of the different models.

| Model | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| Baseline | 99.19% | 84.21% |
| Dropout | 88.96% | 85.84% |
| L2 Regularization | 87.03% | 84.78% |
| Dropout + L2 | 77.37% | 82.64% |
| Final Model | 88.91% | 86.47% |

### Final Test Results

The final model was evaluated on 18,800 unseen test images.

| Metric | Result |
|---|---:|
| Test Accuracy | **86.19%** |
| Correct Predictions | 16,204 |
| Incorrect Predictions | 2,596 |
| Total Test Images | 18,800 |

### Results Analysis

- The baseline model achieved high training accuracy but showed signs of overfitting.
- Dropout improved validation performance compared with the baseline.
- L2 regularization helped control large model weights.
- Combining Dropout and L2 did not improve performance in this experiment.
- The final model achieved 86.19% test accuracy, demonstrating its ability to classify most unseen handwritten characters correctly.

## 📋 Model Evaluation

The final model is evaluated using:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many predicted samples of a class are actually correct.
- **Recall:** Measures how many actual samples of a class are correctly identified.
- **F1-Score:** Combines precision and recall.
- **Support:** Shows the number of actual samples in each class.

A classification report is generated using Scikit-learn.

The project also visualizes:
- Correctly classified images.
- Incorrectly classified images.
- Training and validation accuracy curves.
- Training and validation loss curves.

## 📁 Project Structure

```text
Neural-Network-Project/
│
├── Neural_project.ipynb
│
├── archive/
│   ├── emnist-balanced-train.csv
│   └── emnist-balanced-test.csv
│
├── saved_models/
│   ├── baseline.keras
│   ├── dropout.keras
│   ├── l2.keras
│   ├── dropout_l2.keras
│   ├── final.keras
│   ├── training_histories.pkl
│   └── model_comparison.csv
│
└── EMNIST_Project_Models.zip
```

*Note: The dataset and generated model files must be placed in their corresponding directories after downloading or running the notebook.*

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Neural-Network-Project
```

### 2. Install Dependencies

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn tensorflow-datasets
```

### 3. Prepare the Dataset

Download the EMNIST Balanced CSV files and place them inside the `archive/` directory:

```text
archive/
├── emnist-balanced-train.csv
└── emnist-balanced-test.csv
```

### 4. Configure Dataset Paths

Update the dataset paths in the notebook to match your local environment:

```python
train_path = "archive/emnist-balanced-train.csv"
test_path = "archive/emnist-balanced-test.csv"
```

### 5. Run the Notebook

Open the notebook using Jupyter Notebook or Google Colab:

```bash
jupyter notebook Neural_project.ipynb
```

Run the notebook cells sequentially to preprocess the dataset, train the models, evaluate performance, and save the results.

## 💾 Saved Models

All trained models are saved in Keras format (`.keras`).

To load the final trained model:

```python
from tensorflow import keras

model = keras.models.load_model(
    "saved_models/final.keras"
)
```

To make predictions on new preprocessed images:

```python
predictions = model.predict(new_images)

predicted_classes = predictions.argmax(axis=1)
```

The input images must follow the same preprocessing steps used during training, including normalization, orientation correction, and flattening into 784 features.

## 🔮 Future Improvements

Potential improvements include:

- Implementing Convolutional Neural Networks (CNNs).
- Applying data augmentation techniques.
- Improving performance on visually similar characters.
- Performing more extensive hyperparameter tuning.
- Analyzing the confusion matrix to identify difficult classes.
- Improving test accuracy through architecture optimization.

## 🏁 Conclusion

This project demonstrates the complete workflow of developing an Artificial Neural Network for handwritten character recognition.

By comparing baseline and regularized models, performing hyperparameter tuning, and evaluating the final model on unseen data, the project highlights the importance of preprocessing, regularization, and model evaluation in deep learning.

The final model achieved **86.19% test accuracy** on the EMNIST Balanced dataset.

---

**Project Type:** Deep Learning / Artificial Neural Networks / Image Classification

**Dataset:** EMNIST Balanced

**Framework:** TensorFlow & Keras
