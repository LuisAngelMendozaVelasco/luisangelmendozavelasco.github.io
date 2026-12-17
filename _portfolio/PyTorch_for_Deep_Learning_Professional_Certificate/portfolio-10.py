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
# # Landscape classification

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-10.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Train a simple ResNet to classify different types of landscapes from aerial images.

# %% [markdown]
# [ResNet (Residual Network)](https://en.wikipedia.org/wiki/Residual_neural_network) is a deep convolutional neural network architecture that enables the efficient training of very deep networks (100+ layers) by solving the vanishing gradient and degradation problems.
#
# Its core innovation is the residual block, which uses skip connections (or shortcut links) to add the input of a layer directly to its output.
# This allows the network to learn residual functions (the difference between input and output) rather than complete mappings, making it significantly easier to optimize and allowing gradients to flow directly through the network during backpropagation.

# %% [markdown]
# ## Import libraries

# %%
import kagglehub
from torchvision import transforms
from torch.utils.data import DataLoader, random_split, Dataset
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import torchvision
from datetime import datetime
from torch import nn, optim
import torch
from torchinfo import summary
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# We will work with the [Skyview Multi-Landscape Aerial Imagery Dataset](https://www.kaggle.com/datasets/ankit1743/skyview-an-aerial-landscape-dataset), a collection of **12,000 satellite images**, each of **256x256 pixels**. We are to train a model that can accurately classify these images into **15 distinct categories**. The dataset is rich and varied, featuring everything from natural landscapes like `Forest`, `River` and `Mountain` to man made structures such as `Airport`, `Highway`, and `Residential zones`.

# %%
# Download the dataset from Kaggle.
kagglehub.dataset_download("ankit1743/skyview-an-aerial-landscape-dataset", output_dir="/tmp/skyview-an-aerial-landscape-dataset")

# Set the path to the root directory of the image dataset.
dataset_path = "/tmp/skyview-an-aerial-landscape-dataset/Aerial_Landscapes/"

# Transformations for the training set (with augmentation)
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(size=(100, 100), scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor()
])

# Transformations for test/validation set (no augmentation)
test_transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor()
])


# %%
class TransformedDataset(Dataset):
    """
    A wrapper dataset that applies a given transformation to a subset.

    This allows for different transformations to be applied to datasets that
    have already been split, such as training and validation sets.

    Args:
        subset (torch.utils.data.Subset): The dataset subset to wrap.
        transform (callable): The transformation pipeline to apply to the images.
    """
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
        # Inherit class attributes from the original full dataset
        self.classes = subset.dataset.classes
        self.class_to_idx = subset.dataset.class_to_idx

    def __len__(self):
        """Returns the total number of samples in the subset."""
        return len(self.subset)

    def __getitem__(self, idx):
        """
        Retrieves an image and its label from the subset and applies the
        transformation to the image.

        Returns:
            tuple: A tuple containing the transformed image and its label.
        """
        img, label = self.subset[idx]
        
        return self.transform(img), label


# %%
# Load the entire dataset from the specified path without applying any transformations yet.
dataset = torchvision.datasets.ImageFolder(root=dataset_path, transform=None)

# Perform a random split of the dataset
train_dataset, validation_dataset, test_dataset = random_split(dataset, [0.8, 0.1, 0.1])

# Wrap the subsets with the custom TransformedDataset class to apply the appropriate transformations.
train_dataset = TransformedDataset(subset=train_dataset, transform=train_transform)
validation_dataset = TransformedDataset(subset=validation_dataset, transform=test_transform)
test_dataset = TransformedDataset(subset=test_dataset, transform=test_transform)

# Create the DataLoader for the training set with shuffling enabled.
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
# Create the DataLoader for the testing set with shuffling disabled for consistent evaluation.
test_dataloader = DataLoader(test_dataset, batch_size=32)
# Create the DataLoader for the validation set with shuffling disabled for consistent evaluation.
validation_dataloader = DataLoader(validation_dataset, batch_size=32)

print("Number of training samples:", len(train_dataset))
print("Number of validation samples:", len(validation_dataset))
print("Number of test samples:", len(test_dataset))
print("Image size:", tuple(train_dataset[0][0].shape))

# %% [markdown]
# ## Visualize the dataset

# %%
indexes = np.random.choice(range(len(train_dataset)), size=16, replace=False)
samples = [train_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

for ax, sample in zip(axs.flatten(), samples):
    ax.imshow(sample[0].permute(1, 2, 0))
    ax.set_title(f"{train_dataset.classes[sample[1]]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
plt.figure()
sns.countplot(x=train_dataset.classes, stat="percent", legend=False)
plt.xticks(range(len(train_dataset.classes)), train_dataset.classes, rotation=90)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()


# %% [markdown]
# ## Build the ResNet model

# %% [markdown]
# We'll build a model using the ResNet style of architecture that will use a `ResidualBlock`. This block introduces a **"skip connection"** or **"shortcut"** that runs in parallel to the main convolutional layers. This simple addition is the elegant solution to the vanishing gradient problem. It creates an express lane for the learning signal to travel back through the network, ensuring that even the earliest layers get strong, clear updates. By adding the original input back at the end of the block, we're also reframing the learning task: the network now only needs to learn the *residual*, or the change from the input, which is often much easier.

# %%
class ResidualBlock(nn.Module):
    """
    A fundamental building block for ResNet architectures.

    This block implements a residual connection, allowing the network to learn
    an identity function if needed. It consists of a main path with two
    convolutional layers and a "skip connection" that adds the input of the
    block to its output. This helps mitigate the vanishing gradient problem in
    very deep networks.

    Args:
        in_channels (int): The number of channels in the input tensor.
        out_channels (int): The number of channels produced by the convolutions.
        stride (int, optional): The stride for the first convolutional layer,
                                used for downsampling. Defaults to 1.
        downsample (nn.Module, optional): A module to downsample the input
                                            (identity) so its dimensions match the
                                            output for the skip connection.
                                            Defaults to None.
    """
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        # Initialize the parent nn.Module.
        super().__init__()

        # First component of the main path: Conv -> BatchNorm -> ReLU.
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Second component of the main path: Conv -> BatchNorm.
        # Note: The final ReLU is applied after the skip connection.
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        # Optional downsampling layer for the skip connection.
        self.downsample = downsample

    def _initial_forward(self, x):
        """Defines the main convolutional path of the block."""
        out = self.conv_block_1(x)
        out = self.conv_block_2(out)
        
        return out

    def forward(self, x):
        """
        Defines the forward pass, combining the main path and the skip connection.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor of the residual block.
        """
        # Store the input for the skip connection.
        identity = x

        # Pass the input through the main convolutional path.
        out = self._initial_forward(x)

        # If needed, apply downsampling to the identity to match dimensions.
        if self.downsample is not None:
            identity = self.downsample(x)

        # Add the original input (identity) to the output of the main path.
        out += identity

        # Apply the final activation function.
        out = nn.functional.relu(out)

        # Return the final output of the block.
        return out


# %% [markdown]
# The `SimpleResNet` class assembles the `ResidualBlocks` into a full network.

# %%
class SimpleResNet(nn.Module):
    """
    A simplified ResNet-style architecture for image classification.

    This network is built by stacking ResidualBlock modules. It consists of an
    initial convolutional layer, followed by three main stages of residual
    blocks, and a final classification head with global average pooling.

    Args:
        num_classes (int, optional): The number of output classes for the final
                                        classification layer. Defaults to 5.
        num_blocks (list of int, optional): A list defining the number of
                                            ResidualBlocks in each of the three
                                            main stages. Defaults to [2, 2, 2].
    """
    def __init__(self, num_classes=5, num_blocks=[2, 2, 2]):
        # Initialize the parent nn.Module.
        super().__init__()

        # Store the number of classes for the final layer.
        self.num_classes = num_classes
        
        # Initialize the number of input channels for the first residual stage.
        self.in_channels = 32

        # Define the initial convolutional layer.
        self.initial_block = self._get_initial_block()

        # Construct the main stages of the network using residual blocks.
        self.res_block1 = self._make_residual_block(32, num_blocks[0], stride=1)
        self.res_block2 = self._make_residual_block(64, num_blocks[1], stride=2)
        self.res_block3 = self._make_residual_block(128, num_blocks[2], stride=2)

        # Define the final classification head.
        self.final_block = self._get_final_block()

    def _make_residual_block(self, out_channels, num_blocks, stride):
        """
        Builds a residual stage by stacking multiple ResidualBlocks.

        Args:
            out_channels (int): The number of output channels for the blocks.
            num_blocks (int): The number of blocks to stack in this stage.
            stride (int): The stride for the first block, used for downsampling.

        Returns:
            nn.Sequential: A sequential container of the stacked blocks.
        """
        # Initialize the downsample layer as None.
        downsample = None
        
        # Define the downsample layer if stride is not 1 or if channel dimensions change.
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        # Initialize a list to hold the layers for this stage.
        layers = []
        
        # The first block in a stage handles downsampling and channel changes.
        first_block = ResidualBlock(self.in_channels, out_channels, stride, downsample)
        layers.append(first_block)
        
        # Update the number of input channels for the subsequent stage.
        self.in_channels = out_channels

        # Add the remaining residual blocks for this stage.
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))

        # Return the blocks wrapped in a sequential container.
        return nn.Sequential(*layers)

    def _get_initial_block(self):
        """Constructs the initial convolutional layer of the network."""
        initial_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        return initial_block

    def _get_final_block(self):
        """Constructs the final classification head of the network."""
        final_block = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, self.num_classes),
        )
        
        return final_block

    def forward(self, x):
        """
        Defines the forward pass for the SimpleResNet.

        Args:
            x (torch.Tensor): The input image tensor.

        Returns:
            torch.Tensor: The output logits from the final classification layer.
        """
        # Pass input through the initial convolutional block.
        out = self.initial_block(x)
        
        # Pass through the three main stages of residual blocks.
        out = self.res_block1(out)
        out = self.res_block2(out)
        out = self.res_block3(out)
        
        # Pass through the final classification head.
        out = self.final_block(out)
        
        # Return the final output logits.
        return out


# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# Determine the number of unique classes from the dataset's properties.
num_classes = len(train_dataset.classes)

# Create an instance of the SimpleResNet model.
resnet = SimpleResNet(num_classes=num_classes)
resnet = resnet.to(device)

summary(resnet, input_size=(32, 3, 100, 100))


# %% [markdown]
# ## Train the model

# %% [markdown]
# We will now train our model using a **16 bit mixed precision strategy** to accelerate performance. This optimization is implemented using **PyTorch's own built in libraries**.

# %%
def train(model, loss_function, optimizer, dataloader, device):
    """
    Trains a PyTorch model for a single epoch.

    This function iterates over the training dataset, performs the forward and
    backward passes, and updates the model's weights. It also tracks and
    prints the loss and accuracy at specified intervals.
    """
    # Initialize a gradient scaler for mixed-precision training.
    # Gradient scaling is not supported on MPS, so it's conditionally enabled.
    use_scaler = device != "mps"
    scaler = torch.GradScaler() if use_scaler else None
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

        # Use autocast for mixed-precision forward pass.
        with torch.autocast(device_type=device, dtype=torch.float16):
            # Perform a forward pass to get model predictions
            y_pred = model(X)
            # Calculate the loss for the current batch
            loss = loss_function(y_pred, y)

        # If using a scaler (e.g., on CUDA), scale the loss and perform a backward pass.
        if use_scaler:
            scaler.scale(loss).backward()
            # Update the model weights using the scaled gradients.
            scaler.step(optimizer)
            # Update the scaler for the next iteration.
            scaler.update()
        # If not using a scaler (e.g., on CPU/MPS), perform a standard backward pass.
        else:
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

            with torch.autocast(device_type=device, dtype=torch.float16):
                y_pred = model(X)
                loss = loss_function(y_pred, y)
            
            validation_loss += loss.item()
            validation_accuracy += (y_pred.argmax(1) == y).sum().item()

    validation_loss /= number_batches
    validation_accuracy /= size

    return validation_accuracy, validation_loss


# %%
# Use CrossEntropyLoss, a standard loss function for multi-class classification tasks.
loss_function = nn.CrossEntropyLoss()

# Create an Adam optimizer to update the weights of the ResNet model.
optimizer = optim.Adam(resnet.parameters(), lr=0.001)

# Define the total number of full training cycles (epochs) to run.
epochs = 10

history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}

# Train and evaluate the model for the specified number of epochs
for epoch in range(epochs):
    start_time = datetime.now()
    accuracy, loss = train(resnet, loss_function, optimizer, train_dataloader, device)
    val_accuracy, val_loss = validation(resnet, loss_function, validation_dataloader, device)
    stop_time = datetime.now()

    history["accuracy"].append(accuracy)
    history["loss"].append(loss)
    history["val_accuracy"].append(val_accuracy)
    history["val_loss"].append(val_loss)

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - accuracy: {accuracy:.4f} - loss: {loss:.4f} - val_accuracy: {val_accuracy:.4f} - val_loss: {val_loss:.4f}")

# %% [markdown]
# The plots clearly illustrate the powerful advantage of the ResNet style architecture. These results strongly indicate that the residual connections are the key difference maker. By providing a "shortcut" for the gradient to flow through the network, they help prevent the vanishing gradient. This allows the ResNet style model to learn more effectively from the data, leading to the more stable learning, lower loss, and high final accuracy.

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
# Seeing our model's predictions on individual images is a great way to move beyond aggregate scores and get a true qualitative feel of it. This is where we can see what our model gets right and, more importantly, where it might be making mistakes.

# %%
# Put the model in eval mode
resnet.eval()

indexes = np.random.choice(range(len(test_dataset)), size=16, replace=False)
samples = [test_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(10, 10))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0).to(device)
        y_pred = resnet(X).argmax(1).item()
        ax.imshow(sample[0].permute(1, 2, 0), cmap="gray")
        ax.set_title(f"True: {test_dataset.classes[sample[1]]} \nPred: {test_dataset.classes[y_pred]}")
        ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# To truly understand the impact of the skip connections, you need a more nuanced story that reveals where the ResNet style architecture excels.

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for X_test, y_test in test_dataloader:
        X_test = X_test.to(device)
        y_test_ += y_test.tolist()
        y_pred = resnet(X_test).argmax(1)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, target_names=test_dataset.classes, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=test_dataset.classes, xticks_rotation="vertical")
plt.grid(False)
plt.show()
