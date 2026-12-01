import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# loads data set
diabetes = load_diabetes(as_frame = True)

# checks shape of data set
print(diabetes.data.shape)
print(diabetes.target.shape)
print(diabetes.frame.shape)

# gives summary statistics of diabetes. no missing values so no need for imputation. 
# target statistics are on much larger than the rest of the columns.
print(diabetes.frame.describe())

# shows a correlation matrix of diabetes. bmi and s5 correlate most with target; 
# s1 and s2 are highly correlated with each other (0.90)
matrix = diabetes.frame.corr()
print(matrix)

# s1 and s2 correlate with each other so they carry overlapping information. both are weakly correlated with target
X = diabetes.frame.drop(["s1", "s2", "target"], axis = 1)
y = diabetes.frame["target"]

# check the shape and row counts before the split to make sure everything is correct
print(X.shape)
print(y.shape)
print(X.count())
print(y.count())

# histogram of y. histogram shows right skewness which doesnt affect linear regression as it doesnt require normal distribution
plt.figure()
plt.hist(y)
plt.show()

# split X and y so that they can be fit on the model. random_state is set so that it is reproducible. 
# test size is set to 0.2 so that the data is split 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 42, test_size = 0.2)

# creates the linear regression model and fit onto training data
model = LinearRegression().fit(X_train, y_train)

# predict model on the test data
y_prediction = model.predict(X_test)

# evaluates the variance in target. outputs 0.4689420089396096 which means around 47% variance
print(r2_score(y_test, y_prediction))

# evaluates the average squared prediction error
print(mean_squared_error(y_test, y_prediction))

# evaluates average squared prediction error and its square root in target units
mse = mean_squared_error(y_test, y_prediction)
print(mse)
print(np.sqrt(mse))

# single feature model for bmi as bmi has the highest correlation with target
bmi_model = LinearRegression().fit(X_train[["bmi"]], y_train)
bmi_pred = bmi_model.predict(X_test[["bmi"]])

# scatter plot of the test data points of bmi
plt.figure()
plt.scatter(X_test["bmi"], y_test)

# sorted by bmi so the line goes straight through the points
bmi_sorted = X_test[["bmi"]].sort_values("bmi")
plt.plot(bmi_sorted["bmi"], bmi_model.predict(bmi_sorted), color = "red")

plt.show()

