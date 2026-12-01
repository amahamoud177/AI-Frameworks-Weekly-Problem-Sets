# Give three examples of features you could engineer from a 'date_of_birth' column

# 1. you can create a year column
# 2. you can transform it to an age column
# 3. you can create a generation column

# Why do we use sin/cos cyclical encoding for features like hour of the day?
# Machine Learning algorithms struggle with time-based data because it is cyclical. Hours 23 and 0 are only 1 hour apart but as raw numbers they would far apart
# sin and cos encode by putting each hour on a circle so that they are closer

# Shreya is building a credit scoring model. She has features: monthly_income,
# monthly_expenses, credit_limit, and current_balance. What features should she engineer and why?

# Sherya can use monthly_expense / monthly_income to figure out affordability
# Sherya can use current_balance / credit_limit can be used to assess how much credit is being used
# Sherya can use credit_limit - current_balance to see how much credit a customer has

# Code for the RFECV on the wine data set assignment
import matplotlib.pyplot as plt
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold
wine = load_wine(as_frame = True)
X, y = wine.frame.drop(["target"], axis = 1), wine.target

# check shapes, class counts, missing values and summary statistics of X and y
print(X.shape)
print(y.shape)
print(X.isnull().sum())
print(y.value_counts())
print(X.describe())

# assign RandomForestClassifier to variable 'estimator' so that it can be used for RFECV
estimator = RandomForestClassifier(random_state = 42)

# assign StratifiedKFold to variable so that it can be used for RFECV. shuffle is set to True so that each fold is a random sample
cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

# assign RFECV to selector. RFECV cross validation handles evaluation so no splitting is needed
selector = RFECV(estimator = estimator, step = 1, cv = cv, scoring = "accuracy")

# fit RFECV onto X and y
selector.fit(X, y)

# shows the number of features per sample.
print(selector.n_features_)

# shows which features were dropped and kept
print(X.columns[selector.support_])

