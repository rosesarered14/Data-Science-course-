# Data Science Course: Individual Assessment

## Project Title and Description:

Classification of breast masses as benign or malignant through analysis of cell-nucleus properties

* This project is using the Breast Cancer Wisconsin dataset, which details features of cell nuclei from breast masses, as obtained via digitalised fine-need aspirate images.
* It first explores the data, through calculating averages, plotting distributions, and evaluating correlation of features, in order to gain insight into the structure of the dataset, and possible questions that may be asked about it
* Next, it trains and tests a regression model to assess whether the feature "mean perimeter" (which defines the mean perimeter of the nucleus, in terms of pixel measurements) can be used to predict features such as "mean concavity" and "mean radius". This analysis could also be applied to other features of the dataset.
* The next aim of this project is to generate a k-nearest neighbours classification model, allowing prediction of whether a mass is benign or malignant from analysis of the features.
* Beyond this, the project is applicable to supervised classification of a number of datasets, allowing thorough visualisation of generation of the model.

## Installation 

This project was done using Python (version 3.13.18) in Google Colab. 

The required dependencies are installed throughout the code, but are as follows: 

```
from sklearn.datasets import load_breast_cancer
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from pandas.plotting import scatter_matrix
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

```

As the Breast Cancer Wisconsin dataset in built-in within the sklearn module, it can be easily imported, then loaded in the correct format for classification analysis via:

```
X, y = load_breast_cancer(as_frame=True, return_X_y=True)

```

## Usage

Running the main script allows descriptive analysis, correlation analysis and training of a classification model on the Breast Cancer Wisconsin dataset

### Features

| Feature     | Description |
| ----------- | ----------- |
| Descriptive statistics     | Calculations of averages and analysis of distributions via plots, to assess baseline characteristics of data      |
| Correlation analysis  | Calculation and visualisation of correlation between features        |
| Regression Model|  Generating a regression model to assess whether one feature can be used to predict another |
| Classification model on 2 features | Generation of the k-nearest neighbours model, limited to 2 features to allow visualisation of accuracy |
| Classification model expanded to whole dataset | Analysis of the complete dataset, with scaling and principal component analysis |

### Example code: 

Running of the overall classification model, using scaling and PCA, is achieved as follows:

```
train_X, test_X, train_y, test_y = train_test_split (X, y, random_state=42)
scaled_pca_knn = make_pipeline(StandardScaler(), PCA(n_components=6), KNeighborsClassifier())
scaled_pca_knn.fit(train_X, train_y)
print(f"Scaling + PCA (6) + kNN Accuracy: {scaled_pca_knn.score(test_X, test_y):.2f}")

```
### Alternate datasets:
This project can be altered for classification of an alternative dataset, as long as there is features and a target variable (which must contain discrete classes).

The dataset can be prepared as follows:

```
df=pd.read_csv(".csv")

X = pd.DataFrame(data=df,columns=[""])
y = pd.Series(data=df[""])
y = y.astype("category")

```
## Example output:

The output of the the regression model is as follows:

```
The model predicts 0.5711335662673016 % of variation within the data

```


The output of the final classification model is as follows:

```
Scaling + PCA (6) + kNN Accuracy: 0.96

```



