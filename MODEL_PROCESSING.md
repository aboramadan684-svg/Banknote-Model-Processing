# Data Preprocessing – Banknote Authentication

**Module:** Data Preprocessing  
**Project:** Banknote Authentication Using Machine Learning

## 1. Overview
This module prepares the dataset for Machine Learning by separating input features from the target column and splitting the data into training and testing sets.

## 2. Data Preparation
The dataset is divided into:
- 80% Training Data.
- 20% Testing Data.

The input features are stored in `X`, while the target column is stored in `y`.

## 3. Implementation

```python
from sklearn.model_selection import train_test_split
from data_exploration import load_data

def prepare_data():
    df = load_data()
    X = df.drop("class", axis=1)
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data()

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)
```

## 4. Code Explanation
- `train_test_split`: Imports the function used to split the dataset.
- `load_data()`: Loads the dataset from the Data Exploration module.
- `df.drop("class", axis=1)`: Separates the input features.
- `df["class"]`: Selects the target column.
- `test_size=0.2`: Assigns 20% of the data to testing.
- `random_state=42`: Makes the split reproducible.
- `return`: Returns the training and testing data.

## 5. Input and Output
**Input:** The original dataset.

**Output:**
- `X_train`
- `X_test`
- `y_train`
- `y_test`

## 6. Dependencies
- Python
- Pandas
- Scikit-learn

## 7. Related Modules
- `data_exploration.py`
- `model_training.py`
- `model_prediction.py`
- `model_evaluation.py`

## 8. Execution
```bash
python data_preprocessing.py
```

## 9. Conclusion
The Data Preprocessing module prepares the dataset and separates it into training and testing sets so that the Machine Learning model can be trained and evaluated.