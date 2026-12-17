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
# # Handwritten Digits Recognition

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-2.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Create a neural network that can recognize handwritten digits from the MNIST dataset.

# %% [markdown]
# ## Import libraries

# %%
import torchvision
from torchvision import transforms
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from datetime import datetime
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# The [MNIST dataset](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html) is a classic benchmark for image classification and is often considered the “hello world” of computer vision. It contains 60,000 training images and 10,000 test images. Each image is 28 by 28 pixels, in grayscale, showing a single handwritten digit from 0 to 9.
#
# Before a model can learn from this data, we need to convert the images into numbers that a neural network can process. Each pixel becomes a numerical value representing its brightness, and together these numbers form a tensor, which is the format PyTorch models use for computation.
#
# We’ll start by loading the MNIST training data directly from torchvision, PyTorch’s library for computer vision tasks. The function **transforms.ToTensor()** converts the PIL image into a PyTorch tensor and scales its pixel values from the original 0–255 range to values between 0 and 1.
#
# The final step is to create DataLoader instances. A `DataLoader` takes our `Dataset` and serves it in manageable chunks called **batches**. This is essential for training on large datasets, as it avoids loading all the data into memory at once. Shuffling is critical during training because it randomizes the order of samples in each pass (epoch). This prevents the model from memorizing patterns in the dataset order and helps it generalize better.

# %%
# Download training and test data from open datasets
dataset_train = train_dataset = torchvision.datasets.MNIST(
    root="/tmp/",       # Path to the directory where the data is/will be stored
    train=True,         # Specify that you want the training split of the dataset
    download=True,      # Download the data if it's not found in the root directory
    transform=transforms.ToTensor()
)
dataset_test = torchvision.datasets.MNIST(root="/tmp/", train=False, download=True, transform=transforms.ToTensor())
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

# %%
indexes = np.random.choice(range(len(dataset_train)), size=16, replace=False)
samples = [dataset_train[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

for ax, sample in zip(axs.flatten(), samples):
    ax.imshow(sample[0].permute(1, 2, 0), cmap="gray")
    ax.set_title(f"{sample[1]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
plt.figure()
sns.countplot(x=dataset_train.targets, stat="percent", legend=False)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()


# %% [markdown]
# ## Build the neural network

# %% [markdown]
# We'll create a custom model by creating a class that inherits from PyTorch's [nn.Module](https://pytorch.org/docs/stable/generated/torch.nn.Module.html). This pattern is flexible and gives you full control over the model’s structure.
#
# Every nn.Module class has two essential parts:
# - The `__init__` method is where we define and initialize the layers our model will use, like gathering your tools before starting a job.
# - The `forward` method is where we define the exact path the data takes as it flows through those layers.

# %%
class NeuralNetwork(nn.Module):
    """
    A simple deep neural network model for the MNIST dataset.

    This model consists of a flatten layer followed by two linear layers
    with a ReLU activation function. It is designed for classification tasks
    on 28x28 grayscale images.
    """
    def __init__(self):
        """
        Initializes the layers of the neural network.
        """
        super().__init__()
        self.network = nn.Sequential(
            # Initializes a layer to flatten the input tensor.
            # 28x28 input image to a 784-dimensional vector.
            nn.Flatten(),
            # Defines the first linear layer with 784 input features and 128 output features.
            nn.Linear(784, 128),
            # Applies the rectified linear unit activation function.
            nn.ReLU(),
            # Defines the second linear layer with 128 input features and 10 output features.
            nn.Linear(128, 10)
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

# %% [markdown]
# The `train()` function encapsulates all the logic for a single training epoch, which is one full pass through the dataset. Each iteration over a single batch of data within that epoch is called a step. As a reminder, this function performs these key operations:
#
# - `Model Preparation`: Before iterating over the data, it prepares the model by moving it to the correct device and setting it to training mode with model.train().
# - `Core Training Loop`: For each batch of data, it executes the essential five-step training sequence: clearing gradients, running a forward pass, calculating loss, performing backpropagation, and updating the model's weights.
# - `Progress Reporting`: Finally, it tracks the running loss and accuracy to monitor how well the model is learning.
#
# After training our model, we need a way to measure its performance on data it has never seen before. While the training process shows how well the model is learning the training data, `validation()` function reveals whether it can generalize that learning to new examples. It's similar to the training loop but optimized for inference, with a few key differences:
#
# - **Setup for Inference**: The model is set to evaluation mode with `model.eval()` and gradient calculations are disabled using a `torch.no_grad()` block. These steps are essential for correct results and make the process faster and more memory-efficient.
#
# - **Simplified Forward Pass**: The loop is much simpler than in training. It only performs a forward pass to get the model's predictions and calculate accuracy. There are no loss calculations, backpropagation, or weight updates with an optimizer.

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
            y_pred = model(X)
            loss = loss_function(y_pred, y)
            validation_loss += loss.item()
            validation_accuracy += (y_pred.argmax(1) == y).sum().item()

    validation_loss /= number_batches
    validation_accuracy /= size

    return validation_accuracy, validation_loss


# %% [markdown]
# Before training, set up two essential components:
#
# - `The Loss Function`: We'll use [nn.CrossEntropyLoss](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) as our loss function. This is the standard choice for multi-class classification tasks like MNIST because it is specifically designed to measure the error when a model has to choose one class from several possibilities (i.e., one digit from 0-9).
# - `The Optimizer`: We'll use [optim.Adam](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html), a popular and highly effective optimizer. The optimizer's job is to update the model's weights to minimize the loss. Adam is known for adapting the learning rate as it trains, which often helps the model learn more quickly and reliably than other optimizers.
#
# The training loop runs for a set number of epochs, where each epoch represents one complete pass through the entire dataset. Training for multiple epochs lets the model see the data repeatedly, gradually adjusting its internal weights to improve accuracy.
#
# The logic inside each epoch is straightforward and follows a standard pattern:
#
# - First, you call the `train()` function to train the model on all the training data.
# - Immediately after, we call the `validation()` function to measure the model's performance on the unseen validation data. This is a vital step to check if the model is actually learning to generalize or if it's just memorizing the training set.
#
# Finally, the loss and accuracy from each epoch are stored in lists so you can analyze the model's progress over time.

# %%
# Set up the Adam optimizer to update the model's parameters with a learning rate of 0.001
optimizer = optim.Adam(model.parameters(), lr=0.001)
# Define the loss function, suitable for multi-class classification
loss_function = nn.CrossEntropyLoss()

epochs = 5
history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}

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

# %% [markdown]
# Plotting the training loss and validation accuracy across epochs helps us evaluate how effectively the model learned.
#
# - **Training Loss**: This plot should show a steady downward trend, indicating that the model is learning from the training data and reducing its error over time.
#
# - **Validation Accuracy**: This plot should show an upward trend as the model improves its ability to generalize to new, unseen data. A rising test accuracy indicates that the model isn’t just memorizing the training set, but is actually learning patterns that transfer to new examples. When the curve begins to flatten, it often means the model has learned as much as it can from the current setup.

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

indexes = np.random.choice(range(len(dataset_train)), size=16, replace=False)
samples = [dataset_train[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0).to(device)
        y_pred = model(X)
        ax.imshow(sample[0].permute(1, 2, 0), cmap="gray")
        ax.set_title(f"True: {sample[1]} \nPred: {y_pred.argmax(1).item()}")
        ax.axis("off")

plt.tight_layout()
plt.show()

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for X_test, y_test in dataloader_test:
        X_test = X_test.to(device)
        y_test_ += y_test.tolist()
        y_pred = model(X_test).argmax(1)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_)
plt.grid(False)
plt.show()
