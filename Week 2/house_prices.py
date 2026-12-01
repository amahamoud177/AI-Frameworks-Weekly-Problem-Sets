# imports pandas, numpy and scilearn modules and libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# loads data set to be analysed
data_set = "train.csv"
house_prices = pd.read_csv(data_set)

# checks columns of data set
print(house_prices.head())

# splits data to target and training, where "SalePrice" is the target variable and everything else is training
X = house_prices.drop(["SalePrice", "Id"], axis = 1)
y = house_prices["SalePrice"]

# finds the sum of all missing values
sum_X_na = X.isna().sum().sort_values(ascending = False)
sum_y_na = y.isna().sum()

# prints only the columns that have missing values, before any are filled
print(sum_X_na[sum_X_na > 0])
print("Missing values in SalePrice:", sum_y_na)

# store missing varibles into variable "missing_cols" so that they can be filled and reassigned to X
missing_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
             "GarageType", "GarageFinish", "GarageQual", "GarageCond",
             "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
             "MasVnrType"]

# fills missing values with None and reassigns back to X
X[missing_cols] = X[missing_cols].fillna("None")

# fills MasVnrArea with 0 as it is numeric
X["MasVnrArea"] = X["MasVnrArea"].fillna(0)

# splits data into test and train and sets random state to 42 so that the data is shuffled and reproducible. test size is set to 0.2 so that the data is split 80% training and 20% testing 
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 42, test_size = 0.2)

# converts MSSubClass to string so that it can be processed.
X_train["MSSubClass"] = X_train["MSSubClass"].astype(str)

# joins training data for exploratory data analysis
train_eda = X_train.join(y_train)

# size of the training data, column types and summary statistics
print(train_eda.shape)
print(train_eda.dtypes.value_counts())
print(train_eda.describe().T)
print(y_train.describe())
print("SalePrice skew:", y_train.skew())
X_test["MSSubClass"] = X_test["MSSubClass"].astype(str)

# histogram of the target. the longer tail on the right shows that a few houses are more expensive than most
plt.figure()
plt.hist(y_train, bins = 40)
plt.xlabel("SalePrice ($)")
plt.ylabel("Number of houses")
plt.title("Distribution of SalePrice (training data)")
plt.tight_layout()
plt.savefig("eda_saleprice.png")
plt.show()

# median price in each neighbourhood, used to check whether a categorical column affects price
neighbourhood_price = train_eda.groupby("Neighborhood")["SalePrice"].median().sort_values()
print(neighbourhood_price)
plt.figure(figsize = (10, 5))
neighbourhood_price.plot(kind = "bar")
plt.ylabel("Median SalePrice ($)")
plt.title("Median SalePrice by neighbourhood")
plt.tight_layout()
plt.savefig("eda_neighbourhood.png")
plt.show()

# splits X_train into numeric columns and catergorical columns 
num_vars = X_train.select_dtypes(include='number').columns.tolist()
cat_vars = X_train.select_dtypes(include='object').columns.tolist()

# fills missing values and uses the median to replace them
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy = "median")),
    ("scaler", StandardScaler()),
])

# fills missing values with the most frequent catergory
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy = "most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown = "ignore")),
])

# combines both pipelins and transforms them separately
transformer = ColumnTransformer([('numerical', num_pipeline, num_vars),
                                 ("categorical", cat_pipeline, cat_vars)])

# fits on training data. results are then used on the test data
X_train_processed = transformer.fit_transform(X_train)
X_test_processed = transformer.transform(X_test)

