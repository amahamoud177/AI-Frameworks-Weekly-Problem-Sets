import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler, minmax_scale

# import data set 
data_set = "iris.csv"
iris = pd.read_csv(data_set)

print(iris.head())

# split data into features and targets
X = iris[["sepal.length", "sepal.width", "petal.length", "petal.width"]]
y = iris["variety"]

print(X.isnull().sum())
print(X.shape)
print(y.shape)
print(y.value_counts())

# apply K-Means function to X (features). Set n_clusters to 3 as it has 3 varieties. random_state set so that results are reproducible.
# n_init is left on auto
k_means = KMeans(n_clusters = 3, random_state = 42, n_init = 'auto')
k_means.fit(X)

# silhouette_score is used to check the performance of KMeans
# adjusted_rand_score is used to check similarity between data clusterings
print(silhouette_score(X, k_means.labels_, metric = 'euclidean'))
print(adjusted_rand_score(y, k_means.labels_))

# function that runs KMeans with fixed settings and returns scores
# KMeans parameters never change so only the data differs
def evaluate_KMeans(data):
    k_means = KMeans(n_clusters = 3, random_state = 42, n_init = 'auto')
    k_means.fit(data)
    sil = silhouette_score(data, k_means.labels_) 
    ari = adjusted_rand_score(y, k_means.labels_) 
    print("Silhouette Score", sil, "Adjusted Rand Score", ari) 
    return sil, ari

# Different preprocessing methods to compare how it affect KMeans
# StandardScaler: rescales each feature to mean 0 and standard deviation 1
# minmax_scale: rescales each feature to the range 0 to 1
X_standardised = StandardScaler().fit_transform(X)
X_min_max = minmax_scale(X)

# fit the model on the raw and preprocessed versions of X for comparison
raw_sil, raw_ari = evaluate_KMeans(X)
standard_sil, standard_ari = evaluate_KMeans(X_standardised)
min_max_sil, min_max_ari = evaluate_KMeans(X_min_max)

# Put the scores into a table: one row per version, one column per metric
scores = pd.DataFrame({
    "Silhouette": [raw_sil, standard_sil, min_max_sil],
    "ARI": [raw_ari, standard_ari, min_max_ari],
}, index = ["Raw", "Standardised", "Min-max"])

# Draw a grouped bar chart straight from the table
scores.plot(kind = "bar")
plt.ylabel("Score")
plt.title("K-means performance by preprocessing method")
plt.xticks(rotation = 0)
plt.show()

# The difference between KMeans and KNN is that KMeans is unsupervised learning and KNN is supervised
# KMeans outputs cluster numbers and KNN outputs the predicted category
# You would use KMeans when you want to find out structure from unknown data whereas KNN would try to predict new data

