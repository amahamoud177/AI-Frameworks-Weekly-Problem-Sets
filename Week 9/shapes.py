import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.transforms import v2
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 32x32 as the layer size depend on the image size
transform = v2.Compose([
    v2.Resize((32, 32)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

full_dataset = torchvision.datasets.ImageFolder(root="shapes/", transform=transform)

# split into training (70% and testing (30%) datasets)
train_size = int(0.7 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(full_dataset,
[train_size, test_size], generator=torch.Generator().manual_seed(42))

trainloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
testloader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

# defines convolutional neural network
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, len(full_dataset.classes))

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# seed so that results are reproducible
torch.manual_seed(42)
net = Net()

# defines loss optimiser and function
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

# train epoch 15 times and record the loss
train_loss = []
net.train()
for epoch in range(15):  
    running_loss = 0.0
    for inputs, labels in trainloader:
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    epoch_loss = running_loss / len(trainloader)
    train_loss.append(epoch_loss)
    print(f"Epoch {epoch + 1}: loss {epoch_loss:.4f}")


print('Finished Training')

# evaluate on unseen data, argmax gives score of predicted classes
net.eval()
all_pred = []
all_labels = []

with torch.no_grad():
    for inputs, labels in testloader:
        outputs = net(inputs)
        predicted = outputs.argmax(dim = 1)
        all_pred.extend(predicted.tolist())  
        all_labels.extend(labels.tolist()) 


print("Accuracy Score: ", accuracy_score(all_labels, all_pred))
print(classification_report(all_labels, all_pred, target_names = full_dataset.classes))

# plot of epoch loss
# line falls at epoch 13 which implies that the model needs more training
plt.figure()
plt.plot(range(1, len(train_loss) + 1), train_loss)
plt.xlabel("Epoch")
plt.ylabel("Training loss (cross-entropy)")
plt.title("Training loss per epoch")
plt.show()

# confusion matrix shows that the model can accurately predict a triangle but struggled with circles and squares
# model is likely undertrained as it confuses classes
ConfusionMatrixDisplay.from_predictions(all_labels, all_pred, display_labels = full_dataset.classes)
plt.title("Confusion matrix: test set")
plt.show()
