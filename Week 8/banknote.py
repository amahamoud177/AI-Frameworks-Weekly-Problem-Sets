import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay


# fetch dataset 
banknote_authentication = fetch_ucirepo(id=267) 
  
# data (as pandas dataframes) 
X = banknote_authentication.data.features 
y = banknote_authentication.data.targets["class"]

# check shapes, class counts, missing values and summary statistics of X and y
print(X.shape)
print(y.shape)
print(X.isnull().sum())
print(y.value_counts())
print(X.describe())

# correlation matrix shows that class has strong negative correlation with variance and skewness
# features have different scaling so they will need to be scaled
matrix = X.join(y).corr()
print(matrix)

# split X and y into training and test sets. as the classes are imbalanced, stratify is set to y so that all the classes have the same proportions
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 42, stratify = y, test_size = 0.2)

# StandardScaler is fitted on the training set only and applied to the test set
# features are on different scales. neural networks work better with standardised data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# set seed to 42 so results are reproducible
torch.manual_seed(42)

# transform scaled X and y into tensors for the neural network. .values on y_train and y_test is used so that they can be converted to Numpy array
X_train_tensor = torch.tensor(X_train_scaled, dtype = torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype = torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype = torch.float32).reshape(-1, 1)
y_test_tensor = torch.tensor(y_test.values, dtype = torch.float32).reshape(-1, 1)

# neural network model. 4 input features 
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )
    def forward(self, x):
            return self.linear_relu_stack(x)

# initalise model, loss function and optimiser. empty array called results collects the loss so that it can be plotted later
model = NeuralNetwork()
loss_fn = nn.BCEWithLogitsLoss()
optimiser = optim.Adam(model.parameters(), lr = 0.01)
results = []

# train the neural network
for epoch in range(100):
    output = model(X_train_tensor)
    loss = loss_fn(output, y_train_tensor)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    results.append(loss.item())
# plot of the epoch loss
plt.plot(results)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.show()

# run model on unseen data to get predictions. 
print(model.eval())
with torch.no_grad():
    test_output = model(X_test_tensor)
    test_prob = torch.sigmoid(test_output)

# convert test data output back to a numpy array so that sklearn metrics can be used to assess the output
# test_pred takes the probabilities and compares them to 0.5. anything above 0.5 becomes 1.0 and anything below becomes 0.0.
# this is done so that sklearn metrics can compare true labels. 
test_pred = (test_prob > 0.5).float()
y_pred = test_pred.numpy().ravel()
y_true = y_test.values

# all have a score of 1.0 which implies that no catergories were confused for one another.
print("Accuracy score: ", accuracy_score(y_true = y_true, y_pred = y_pred))
print("Precision score: ", precision_score(y_true = y_true, y_pred = y_pred))
print("Recall score: ", recall_score(y_true = y_true, y_pred = y_pred))
print("F1 score: ", f1_score(y_true = y_true, y_pred = y_pred))

# confusion matrix shows that there are no false positives or false negatives
conf_matrix = confusion_matrix(y_pred = y_pred, y_true = y_true)
conf_display = ConfusionMatrixDisplay(confusion_matrix = conf_matrix)
conf_display.plot()
plt.show()

