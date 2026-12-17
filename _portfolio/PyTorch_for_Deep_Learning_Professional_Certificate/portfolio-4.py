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
# # Nature classification

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-4.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Build a Convolutional Neural Network to classify flowers, insects and mammals.

# %% [markdown]
# We’ll build a [Convolutional Neural Network (CNN)](https://en.wikipedia.org/wiki/Convolutional_neural_network), a model designed to recognize shapes, textures, and features in visual data.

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
# We'll work with a collection of images taken from the well-known [CIFAR-100]8https://docs.pytorch.org/vision/main/generated/torchvision.datasets.CIFAR100.html dataset. This dataset is a fantastic resource for computer vision tasks, containing thousands of small, 32x32 color images that are perfect for training a CNN.
#
# While CIFAR-100 has 100 different classes, we won't need all of them. To meet the new requirements for our app, we'll focus on a curated selection of 15 classes that fit the theme of a nature classifier. This selection will include flowers, insects and mammals. Specifically, we'll be working with:
#
# - **Flowers**: 'orchid', 'poppy', 'rose', 'sunflower', 'tulip'
# - **Mammals**: 'fox', 'porcupine', 'possum', 'raccoon', 'skunk'
# - **Insects**: 'bee', 'beetle', 'butterfly', 'caterpillar', 'cockroach'
#
# Before we load the dataset, first we need to define the transformation pipelines for it. Since all images in the dataset are already a standard 32x32 size, we don't need to add a resizing step. Our training pipeline will include data augmentation, while both pipelines will convert images to tensors.

# %%
# Training set transformation pipeline
train_transform = transforms.Compose([
    # Randomly flip the image horizontally with a 50% probability.
    transforms.RandomHorizontalFlip(),
    # Randomly flip the image vertically with a 50% probability.
    transforms.RandomVerticalFlip(),
    # Rotate the image by a random angle between -15 and +15 degrees.
    transforms.RandomRotation(15),
    # Convert the image from a PIL Image or NumPy array to a PyTorch tensor.
    transforms.ToTensor()
    ])

# Load the CIFAR-100 training dataset
dataset_train = train_dataset = torchvision.datasets.CIFAR100(
    root='/tmp/',   # Specify the root directory for the dataset
    train=True,     # Indicate that this is the training set
    download=True,  # Download the dataset if needed
    transform=train_transform
)
# Load the CIFAR-100 test dataset
dataset_test = torchvision.datasets.CIFAR100(root="/tmp/", train=False, download=True, transform=transforms.ToTensor())

# Define the class list
target_classes = [
    'orchid', 'poppy', 'rose', 'sunflower', 'tulip', # Flowers
    'fox', 'porcupine', 'possum', 'raccoon', 'skunk', # Mammals
    'bee', 'beetle', 'butterfly', 'caterpillar', 'cockroach' # Insects
]

# Get the list of all class names from the dataset
all_classes = dataset_train.classes
# Get the original integer indices for the target class names
target_indices = [all_classes.index(cls) for cls in target_classes]
# Create a mapping from the original class indices to new, contiguous indices (0, 1, 2, ...)
label_map = {old_label: new_label for new_label, old_label in enumerate(target_indices)}

# Define a helper function to filter a dataset based on the target classes
def _filter_dataset(dataset):
    # Convert the list of targets to a NumPy array for efficient boolean indexing
    targets_np = np.array(dataset.targets)
    # Create a boolean mask to identify which samples belong to the target classes
    indices_to_keep = np.isin(targets_np, target_indices)
    
    # Filter the dataset's image data using the boolean mask
    dataset.data = dataset.data[indices_to_keep]
    
    # Get the original labels of the samples that are being kept
    original_targets_to_keep = targets_np[indices_to_keep]
    # Remap the original labels to the new contiguous labels
    dataset.targets = [label_map[target] for target in original_targets_to_keep]
    
    # Update the dataset's class list to only include the target classes
    dataset.classes = target_classes

    return dataset

# Apply the filtering logic to the full training dataset
dataset_train = _filter_dataset(dataset_train)
# Apply the filtering logic to the full test dataset
dataset_test = _filter_dataset(dataset_test)

# Create validation dataset by splitting the test dataset
dataset_test, dataset_validation = random_split(dataset_test, [0.5, 0.5])

# %% [markdown]
# The final step in the data pipeline is to create `DataLoaders`.

# %%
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
# It's always a good idea to look at a few examples from our training set. This helps confirm that our data has been loaded and processed correctly.

# %%
indexes = np.random.choice(range(len(dataset_train)), size=16, replace=False)
samples = [dataset_train[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

for ax, sample in zip(axs.flatten(), samples):
    ax.imshow(sample[0].permute(1, 2, 0))
    ax.set_title(f"{target_classes[sample[1]]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
plt.figure()
sns.countplot(x=dataset_train.targets, stat="percent", legend=False)
plt.xticks(range(len(target_classes)), target_classes, rotation=90)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()


# %% [markdown]
# ## Build the convolutional neural network

# %% [markdown]
# We'll now build a Convolutional Neural Network (CNN), an architecture specifically designed to "see" and recognize patterns, edges, and textures in images through a series of learnable filters. We'll define your model's structure using PyTorch's nn.Module, combining several types of layers to create a powerful image classifier.
#
# Here's a breakdown of the key layers you'll use:
#
# **Convolutional Layer ([nn.Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html))**
#
# This is the core building block of a CNN, using learnable filters to scan the image for visual features. The output is a set of "feature maps" that highlight where in the image these patterns appear.
#
# - `in_channels`: The number of channels from the previous layer; for the first layer, this is 3 for the RGB color channels.
# - `out_channels`: The number of filters the layer will learn, determining the number of output feature maps.
# - `kernel_size`: The dimensions of the filter, such as a 3x3 grid that examines a pixel and its immediate neighbors.
# - `padding`: Adds a border around the image, allowing the kernel to process edge pixels while preserving the image's dimensions.
#
# **Batch Normalization Layer ([nn.BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html))**
#
# This layer is a pivotal technique for building modern, high performing deep neural networks. It is like a traffic controller for the data flowing between our network's layers. After a convolutional layer processes a batch of images, the outputs (or activations) can have widely varying distributions from one batch to the next. `nn.BatchNorm2d` steps in and normalizes these activations within each mini batch, adjusting them to have a consistent mean and standard deviation. It then uses two learnable parameters to scale and shift this normalized output, allowing the network itself to learn the optimal distribution for the data at that point.
#
# This seemingly simple step provides three profound benefits:
#
# - **It Stabilizes and Accelerates Training**: By keeping the distribution of data consistent between layers, it prevents later layers from having to constantly adapt to a shifting input from the layers before them. This stability allows us to use higher learning rates, which can dramatically speed up how quickly our model learns.
# - **It Acts as a Regularizer**: Because the normalization statistics are calculated for each unique mini batch, it introduces a slight amount of noise into the training process. This noise makes it harder for the model to perfectly memorize the training data, encouraging it to learn more general features and thus reducing overfitting.
# - **It Reduces Sensitivity to Initialization**: The layer makes our model less dependent on the specific random weights it starts with, leading to more reliable and repeatable training results.
#
# By adding `nn.BatchNorm2d`, we are not just adding another layer; weare fundamentally making our model's training process more stable, efficient, and robust.
#
# **ReLU Activation Function ([nn.ReLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html))**
#
# An activation function that introduces non-linearity by changing all negative values in the feature maps to zero. This helps the model learn more complex patterns.
#
# **Max Pooling Layer ([nn.MaxPool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html))**
#
# This layer downsamples the feature maps by reducing their height and width, which makes the network more efficient. It slides a window over the feature map and keeps only the single largest value from that window, discarding the rest.
#
# - `kernel_size`: The size of the window to perform pooling on, such as a 2x2 area.
# - `stride`: The step size the window moves across the image. A stride of 2 with a 2x2 kernel will halve the feature map's dimensions.
#
# **Flatten Layer ([nn.Flatten](https://docs.pytorch.org/docs/stable/generated/torch.nn.Flatten.html))**
#
# A utility layer that unrolls the 2D feature maps into a single 1D vector. This is a necessary step to prepare the data for the fully connected linear layers.
#
# **Linear Layer ([nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html))**
#
# Also known as a fully connected layer, it performs the final classification. It combines the features learned by the convolutional layers into a final prediction.
#
# **Dropout Layer ([nn.Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html))**
#
# A regularization technique that helps prevent overfitting by randomly setting a fraction of neuron activations to zero during training. This forces the network to learn more robust features instead of relying too heavily on any single pattern.

# %%
class ConvolutionalNeuralNetwork(nn.Module):
    """
    Initializes a sequential neural network model for EMNIST classification.
    """
    def __init__(self):
        """
        Initializes the layers of the neural network.
        """
        super().__init__()
        self.network = nn.Sequential(
            # Define the first convolutional block
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Define the second convolutional block
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Define the third convolutional block
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Define the layer to flatten the feature maps
            nn.Flatten(),

            # Define the fully connected (dense) layers
            # Input image is 32x32, after 3 pooling layers: 4x4
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 15)
            )

    def forward(self, x):
        """
        Defines the forward pass of the model.

        Args:
            x: The input tensor of shape (batch_size, channels, height, width).

        Returns:
            The output tensor containing the logits for each class.
        """
        # Passes the tensor through the sequential layers
        x = self.network(x)

        # Return the final output logits
        return x


# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# %%
# Instantiate the model
model = ConvolutionalNeuralNetwork().to(device)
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
# We'll use [nn.CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html). This is the standard loss function for multi-class classification tasks as it's designed to measure the error when a model has to choose one class from several possibilities.
#
# We'll use the [Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html) optimizer. This is a popular and efficient algorithm that updates the model's weights to minimize the loss.

# %%
# Optimizer for the model with weight_decay
optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.0005)
# Define the loss function, suitable for multi-class classification
loss_function = nn.CrossEntropyLoss()

epochs = 50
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

# %% [markdown]
# While the plots show our model's overall performance, looking at individual predictions provides a more intuitive feel for its strengths and weaknesses. We can now see our model in action, visualizing its predictions on random images from the test set. This will show you concrete examples of where it succeeds and where it might be making mistakes.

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
        ax.set_title(f"True: {target_classes[sample[1]]} \nPred: {target_classes[y_pred]}")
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

print(classification_report(y_test_, y_pred_, target_names=target_classes, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=target_classes, xticks_rotation="vertical")
plt.grid(False)
plt.show()
