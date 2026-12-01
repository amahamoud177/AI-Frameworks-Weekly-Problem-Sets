import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# load the data set
breast_cancer = load_breast_cancer(as_frame = True)

# check shape of data set
print(breast_cancer.data.shape)
print(breast_cancer.target.shape)
print(breast_cancer.frame.shape)

# gives summary statistics of breast_cancer. no missing values so no need for imputation. 
print(breast_cancer.frame.describe())

# shows a correlation matrix of breast_cancer. 
matrix = breast_cancer.frame.corr()
print(matrix)

# because target is either 0 or 1, columns that show weak correlation whether positive or negative will be dropped as they dont have linear information
# target is also dropped to prevent leakage
X = breast_cancer.frame.drop(["target", "mean fractal dimension", "texture error", "symmetry error", "smoothness error", "fractal dimension error"], axis = 1)
y = breast_cancer.frame["target"]

print(X.shape)
print(y.shape)

# split X and y so that they can be fit on the model. random_state is set so that it is reproducible. 
# test size is set to 0.2 so that the data is split 80% training and 20% testing
# stratify is set as the classes are imbalanced
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 42, test_size = 0.2, stratify = y)

# a pipeline is used so that when StandardScaler is used, it doesnt scale the entire data set.
logistic_pipeline = Pipeline([
    ("scaler", StandardScaler()), 
    ("model", LogisticRegression(random_state = 42))
])

# fit the training data to the pipeline and predict with the test data
logistic_pipeline.fit(X_train, y_train)
y_prediction = logistic_pipeline.predict(X_test)

# pos_label = 0 (malignant)
# pos_label = 1 (benign)

# precision score is used to test the number of true and false positives 
print("precision score (benign): ", precision_score(y_true = y_test, y_pred = y_prediction, pos_label = 1))
print("precision score (malignant): ", precision_score(y_true = y_test, y_pred = y_prediction, pos_label = 0))

# recall score is used to check the ratio of true positives to false negatives
print("recall score (benign): ", recall_score(y_true = y_test, y_pred = y_prediction, pos_label = 1))
print("recall score (malignant): ", recall_score(y_true = y_test, y_pred = y_prediction, pos_label = 0))

# f1 score is used to interpret the harmonic mean of recall and prediction scores
print("f1 score (benign): ", f1_score(y_true = y_test, y_pred = y_prediction, pos_label = 1))
print("f1 score (malignant): ", f1_score(y_true = y_test, y_pred = y_prediction, pos_label = 0))

# accuracy score is used to determine how accurate a models classification is
# accuracy score: 0.9736842105263158 
print("accuracy score: ", accuracy_score(y_true = y_test, y_pred = y_prediction))

# confusion matrix: 3 mistakes total. 1 malignant predicted benign. 2 benign predicted malignant
conf_maxtrix = confusion_matrix(y_true = y_test, y_pred = y_prediction)
conf_display = ConfusionMatrixDisplay(confusion_matrix = conf_maxtrix, display_labels = breast_cancer.target_names).plot()
plt.show()



