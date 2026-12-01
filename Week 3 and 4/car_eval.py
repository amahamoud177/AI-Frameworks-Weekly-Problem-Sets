import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
car_evaluation = fetch_ucirepo(id=19) 
  
# data (as pandas dataframes) 
X = car_evaluation.data.features 
y = car_evaluation.data.targets
y = y["class"]

# checks for missing values and shape of X and y
print(X.isnull().sum())
print(X.shape)
print(y.shape)
print(y.value_counts())

# split data into test and training and random state set to 42 so that results are reproducible. 
# stratify was used on y to keep proportions the same. Each classes is divided by 80/20. 
# test size is set to 0.2 so that the data is split 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 42, stratify = y, test_size = 0.2)

# OneHotEncoder is used as it transforms catergorical values into binary columns, improves model performance and makes no ordering assumptions
# RandomForestClassifier is used as it handles non linear relationships well and has many trees which prevents overfitting
rfc_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown = 'ignore')),
    ("classifier", RandomForestClassifier(n_estimators = 100, random_state = 42))
])

#DecisionTreeClassifier is used as it is highly interpretable and is faster as it is one tree compared to RandomForestClassifier
dt_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown = 'ignore')),
    ("classifier", DecisionTreeClassifier(random_state = 42))
])

# fit training data to pipelines
rfc_fitted = rfc_pipeline.fit(X_train, y_train)
dt_fitted = dt_pipeline.fit(X_train, y_train)

# fit test data to pipelines for predictions
rfc_prediction = rfc_pipeline.predict(X_test)
dt_prediction = dt_pipeline.predict(X_test)

# accuracy score shows that the accuracy score of RandomForestClassifier is 0.9682080924855492 and DecisionTreeClassifier is 0.9739884393063584
# both scores are high which implies that both models work here well
print(accuracy_score(y_test, rfc_prediction))
print(accuracy_score(y_test, dt_prediction))
print(classification_report(y_test, rfc_prediction))
print(classification_report(y_test, dt_prediction))

# confusion matrices to check actual labels vs predicted labels
conf_matrix_rfc = confusion_matrix(y_test, rfc_prediction)
conf_matrix_dt = confusion_matrix(y_test, dt_prediction)

conf_display_rfc = ConfusionMatrixDisplay(conf_matrix_rfc).plot()
conf_display_dt = ConfusionMatrixDisplay(conf_matrix_dt).plot()
plt.show()