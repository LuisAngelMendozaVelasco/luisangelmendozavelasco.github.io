# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: PTfDL
#     language: python
#     name: python3
# ---

# %% [markdown]
# # EMNIST Letter Detective

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-3.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Create a neural network that can recognize handwritten letters from the MNIST dataset.

# %% [markdown]
# ## Import libraries

# %%
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from torch import nn, optim
import torch
from datetime import datetime
import numpy as np
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# The [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) extends MNIST by providing handwritten **letters** instead of digits. This subset includes **124,800 grayscale images for training** and **20,800 images for testing**, each labeled with one of **26 lowercase letter classes**.
#
# We’ll be using the `letters` split of the EMNIST dataset, which includes handwritten characters from `a` through `z`. To select this subset, we pass `split='letters'` to the EMNIST constructor.
#
# We need to convert the images into a format that PyTorch can work with. To do this, we’ll use `transforms.ToTensor()` to convert the image from a PIL format to a PyTorch tensor.
#
# Our neural network needs input in a structured, consistent format. To achieve that, we’ll use PyTorch’s `DataLoader` to organize our preprocessed letter images into batches—making training more efficient and easier to manage.

# %%
# Load the EMNIST Letters training set
dataset_train = train_dataset = torchvision.datasets.EMNIST(
    root='/tmp/',       # Specify the root directory for the dataset
    split='letters',    # Use the 'letters' subset (26 lowercase classes)
    train=True,         # Indicate that this is the training set
    download=True,      # Download the dataset if needed
    transform=transforms.ToTensor()
)
# Load the EMNIST Letters test set
dataset_test = torchvision.datasets.EMNIST(root="/tmp/", split='letters', train=False, download=True, transform=transforms.ToTensor())
dataset_test, dataset_validation = random_split(dataset_test, [0.5, 0.5])

# Create data loaders
dataloader_train = DataLoader(dataset_train, batch_size=64, shuffle=True)
dataloader_validation = DataLoader(dataset_validation, batch_size=64)
dataloader_test = DataLoader(dataset_test, batch_size=64)

print("Number of training samples:", len(dataset_train))
print("Number of validation samples:", len(dataset_validation))
print("Number of test samples:", len(dataset_test))
print("Image size:", tuple(dataset_train[0][0].shape))

# %% [markdown]
# ## Visualize the dataset

# %% [markdown]
# The images in this dataset aren’t oriented correctly.

# %%
indexes = np.random.choice(range(len(dataset_train)), size=16, replace=False)
samples = [dataset_train[index] for index in indexes]
uppercase_char = [chr(i) for i in range(ord("A"), ord("Z") + 1)]
lowercase_char = [chr(i) for i in range(ord("a"), ord("z") + 1)]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

for ax, sample in zip(axs.flatten(), samples):
    ax.imshow(sample[0].permute(1, 2, 0), cmap="gray")
    ax.set_title(f"{uppercase_char[sample[1] - 1]}/{lowercase_char[sample[1] - 1]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
plt.figure()
sns.countplot(x=dataset_train.targets, stat="percent", legend=False)
plt.xticks(range(len(lowercase_char)), lowercase_char)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()


# %% [markdown]
# ## Build the neural network

# %%
class NeuralNetwork(nn.Module):
    """
    Initializes a sequential neural network model for EMNIST classification.
    """
    def __init__(self):
        """
        Initializes the layers of the neural network.
        """
        super().__init__()
        self.network = nn.Sequential(
            # Flatten the input images
            nn.Flatten(),
            # Middle part should not have more than 5 layers. Only Linear and ReLU layers.
            # Note: Hidden layer units should not exceed 256
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            # Final Layer: SHOULD be Linear Layer
            # Output layer with shape nn.Linear(valid inputs to the layer, num_classes outputs)
            nn.Linear(128, 26)
            )

    def forward(self, x):
        """
        Defines the forward pass of the model.

        Args:
            x: The input tensor.

        Returns:
            The output tensor after passing through the network layers.
        """
        # Passes the tensor through the sequential layers.
        x = self.network(x)

        return x


# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# %%
model = NeuralNetwork().to(device)
print(model)


# %% [markdown]
# ## Train the model

# %%
def train(model, loss_function, optimizer, dataloader, device):
    """
    Trains a PyTorch model for a single epoch.

    This function iterates over the training dataset, performs the forward and
    backward passes, and updates the model's weights. It also tracks and
    prints the loss and accuracy at specified intervals.
    """
    # Set the model to training mode
    model.train()

    size = len(dataloader.dataset)
    number_batches = len(dataloader)
    # Initialize trackers for the entire epoch's loss and accuracy
    train_loss, train_accuracy = 0, 0

    for X, y in dataloader:
        # Move the current batch of data to the specified device
        X, y = X.to(device), y.to(device)

        # Shift target labels down by 1 (adjusting for EMNIST letters dataset)
        y -= 1

        # Clear any gradients from the previous iteration
        optimizer.zero_grad()

        # Perform a forward pass to get model predictions
        y_pred = model(X)

        # Calculate the loss for the current batch
        loss = loss_function(y_pred, y)

        # Perform backpropagation to compute gradients
        loss.backward()

        # Update the model's weights based on the computed gradients
        optimizer.step()

        # Accumulate the loss for tracking and reporting
        train_loss += loss.item()

        # Calculate accuracy metrics for the current batch
        train_accuracy += (y_pred.argmax(1) == y).sum().item()
    
    train_loss /= number_batches
    train_accuracy /= size

    return train_accuracy, train_loss

def validation(model, loss_function, dataloader, device):
    """
    Evaluates the model's accuracy on a validation dataset.

    This function sets the model to evaluation mode, iterates through the validation data,
    and calculates the percentage of correct predictions.
    """
    model.eval()
    size = len(dataloader.dataset)
    number_batches = len(dataloader)
    validation_loss, validation_accuracy = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            y -= 1
            y_pred = model(X)
            loss = loss_function(y_pred, y)
            validation_loss += loss.item()
            validation_accuracy += (y_pred.argmax(1) == y).sum().item()

    validation_loss /= number_batches
    validation_accuracy /= size

    return validation_accuracy, validation_loss


# %%
# Set up the Adam optimizer to update the model's parameters with a learning rate of 0.001
optimizer = optim.Adam(model.parameters(), lr=0.001)
# Define the loss function, suitable for multi-class classification
loss_function = nn.CrossEntropyLoss()

epochs = 10
history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}

# Train and evaluate the model for the specified number of epochs
for epoch in range(epochs):
    start_time = datetime.now()
    accuracy, loss = train(model, loss_function, optimizer, dataloader_train, device)
    val_accuracy, val_loss = validation(model, loss_function, dataloader_validation, device)
    stop_time = datetime.now()

    history["accuracy"].append(accuracy)
    history["loss"].append(loss)
    history["val_accuracy"].append(val_accuracy)
    history["val_loss"].append(val_loss)

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - accuracy: {accuracy:.4f} - loss: {loss:.4f} - val_accuracy: {val_accuracy:.4f} - val_loss: {val_loss:.4f}")

# %%
x_range = [i + 1 for i in range(epochs)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(x_range, history['accuracy'])
ax1.plot(x_range, history['val_accuracy'])
ax1.set_xlabel("Epochs")
ax1.set_ylabel("Accuracy")
ax1.legend(["Training", "Validation"])

ax2.plot(x_range, history['loss'])
ax2.plot(x_range, history['val_loss'])
ax2.set_xlabel("Epochs")
ax2.set_ylabel("Loss")
ax2.legend(["Training", "Validation"])

plt.show()

# %% [markdown]
# ## Evaluate the model

# %%
# Put the model in eval mode
model.eval()

indexes = np.random.choice(range(len(dataset_test)), size=16, replace=False)
samples = [dataset_test[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0).to(device)
        y_pred = model(X).argmax(1).item()
        ax.imshow(sample[0].permute(1, 2, 0), cmap="gray")
        ax.set_title(f"True: {uppercase_char[sample[1] - 1]}/{lowercase_char[sample[1] - 1]} \nPred: {uppercase_char[y_pred]}/{lowercase_char[y_pred]}")
        ax.axis("off")

plt.tight_layout()
plt.show()

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for X_test, y_test in dataloader_test:
        X_test = X_test.to(device)
        y_test -= 1
        y_test_ += y_test.tolist()
        y_pred = model(X_test).argmax(1)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, target_names=lowercase_char, digits=4))

fig, ax = plt.subplots(figsize=(10, 10))
ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=lowercase_char, ax=ax)
plt.grid(False)
plt.show()
