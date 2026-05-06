# Breast Cancer Classification with Artificial Neural Network

This project builds a binary classification model to predict whether a breast tumor is malignant or benign using the Wisconsin Breast Cancer dataset. The notebook performs data loading, exploratory inspection, preprocessing, feature standardization, and training of an Artificial Neural Network (ANN) with TensorFlow/Keras 

## Dataset

The notebook uses the breast cancer dataset with 569 samples and 30 numeric input features, then adds a `label` column as the prediction target . The target is binary, where the dataset summary in the notebook shows labels `0` and `1` and the feature table includes common measurements such as mean radius, texture, perimeter, area, smoothness, and related worst-value features 

## Workflow

1. Load the breast cancer dataset and convert it into a pandas DataFrame 
2. Inspect the first few rows and summary statistics to understand the feature distributions
3. Add the target label column to the DataFrame for supervised learning 
4. Split the data into training and test sets for model evaluation 
5. Standardize the input features before training the neural network, which is important because ANN models are sensitive to feature scale 
6. Define and train a TensorFlow/Keras ANN model for binary classification 

## Model

The notebook trains a neural network for binary classification, which means the output layer is intended to predict one of two classes from the standardized tabular inputs . The training process uses Keras model fitting with validation during training, and the notebook context indicates the use of early stopping to reduce overfitting and stop training when validation loss stops improving .

## Files

- `code.ipynb` — main notebook containing data preparation, exploratory steps, model training, and evaluation .

## Requirements

Install the following Python libraries before running the notebook:

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn jupyter
```

Depending on the notebook version, `ipykernel` may also be needed to run the environment as a Jupyter kernel inside VS Code .

## How to run

1. Create and activate a Python virtual environment.
2. Install the required dependencies.
3. Open the project folder in VS Code.
4. Select the correct Python interpreter or notebook kernel.
5. Open `code.ipynb` and run the cells from top to bottom .

Example setup on Windows CMD:

```bat
py -m venv .venv
.venv\Scripts\activate
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn jupyter ipykernel
python -m ipykernel install --user --name=venv --display-name "Python (.venv)"
```

## Output

The expected output is a trained ANN model that learns from the 30 breast cancer features and predicts the class label for each sample . The notebook also includes intermediate inspection steps such as dataset previews and descriptive statistics to support understanding of the data before training .

## Notes

- Feature scaling is an important preprocessing step for neural networks on tabular data 
- The project is a good beginner-to-intermediate example of medical tabular classification with TensorFlow/Keras 
- The notebook can be extended with evaluation metrics such as confusion matrix, accuracy, precision, recall, and ROC-AUC after training.