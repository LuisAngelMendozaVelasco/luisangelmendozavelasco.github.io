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
# # Land Use

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-11.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Train a DensenseNet model to classify land use from an aerial perpective.

# %% [markdown]
# The [DenseNet](https://arxiv.org/pdf/1608.06993) architecture was designed for maximum feature reuse and parameter efficiency to solve complex problems. The ResNet's skip connections help with training deep networks by preserving the gradient, in contrast, a DenseNet, instead of reusing just one previous layer's output, it accesses the features from all preceding layers.

# %% [markdown]
# ## Import libraries

# %%
import kagglehub
from torchvision import transforms
import torchvision
from torch.utils.data import DataLoader, random_split, Dataset
from torch import nn, optim
from torchvision.models import densenet121
import torch
from datetime import datetime
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# Our model will not just find a residential zone; it will need to learn the subtle visual cues that distinguish between varying housing densities, different forms of architectural construction, and the unique textural patterns that separate a parking lot from a mobile home park or harbor.
#
# The [UC Merced Land Use dataset](https://www.kaggle.com/datasets/zeadomar/uc-mercedland) presents 21 distinct classes, a significant increase in complexity that demands a more discerning model. The dataset is constructed with only 100 images for each category. This scarcity presents a realistic professional challenge, demanding an architecture so efficient that it can deliver strong performance despite the limited data.
#
# A look at the directory structure reveals the granularity of the dataset:
#
#     ./UCMerced_LandUse/Images/
#     ├── agricultural/
#     ├── baseballdiamond/
#     ├── buildings/
#     ├── denseresidential/
#     ├── harbor/
#     ├── mediumresidential/
#     ├── mobilehomepark/
#     ├── parkinglot/
#     ├── runway/
#     ├── sparseresidential/
#     ├── storagetanks/
#     ├── tenniscourt/
#     ├── uc_airplane/
#     ├── uc_beach/
#     ├── uc_chaparral/
#     ├── uc_forest/
#     ├── uc_freeway/
#     ├── uc_golfcourse/
#     ├── uc_intersection/
#     ├── uc_overpass/
#     └── uc_river/

# %%
# Dowload the dataset from Kaggle
kagglehub.dataset_download("zeadomar/uc-mercedland", output_dir="/tmp/uc-mercedland") 

# Define the path to the root directory where the image dataset is stored.
dataset_path = "/tmp/uc-mercedland/B_1 UC MercedLand/UCMerced_LandUse/Images/"

# Create an easy to read list of class names for use in plots and labels.
class_names = [
    'Agricultural', 'Baseball Diamond', 'Buildings', 'Dense Residential', 'Harbor', 'Medium Residential', 'Mobile Home Park', 
    'Parking Lot', 'Runway', 'Sparse Residential', 'Storage Tanks', 'Tennis Court', 'Airplane', 'Beach', 
    'Chaparral', 'Forest', 'Freeway', 'Golf Course', 'Intersection', 'Overpass', 'River'
    ]

# IMAGENET dataset mean and std
mean = [0.485, 0.456, 0.406]
std = [0.485, 0.456, 0.406]

# Transformations for the training set (with augmentation)
train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

# Transformations for validation set (no augmentation)
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

# Load the entire dataset from the specified path without applying any transformations yet.
dataset = torchvision.datasets.ImageFolder(root=dataset_path)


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


# Perform a random split of the dataset.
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
# ImageNet normalization parameters
mean_tensor = torch.tensor(mean).view(3, 1, 1)
std_tensor = torch.tensor(std).view(3, 1, 1)

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

for ax, sample in zip(axs.flatten(), samples):
    # Reverse the normalization to get back to [0, 1] range
    unnormalized_image = (sample[0] * std_tensor) + mean_tensor
    # Clip values to ensure they are strictly within [0, 1]
    unnormalized_image = torch.clamp(unnormalized_image, 0, 1)
    ax.imshow(unnormalized_image.permute(1, 2, 0))
    ax.set_title(f"{class_names[sample[1]]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
plt.figure()
sns.countplot(x=train_dataset.targets, stat="percent", legend=False)
plt.xticks(range(len(class_names)), class_names, rotation=90)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()


# %% [markdown]
# ## Build the DenseNet model

# %% [markdown]
# Each layer in a deep network learns new features, but the rich information from the earliest layers can become diluted as it passes through dozens of transformations. This is especially problematic for a task like ours, where we have **very few training images for many distinct classes**. In such a data-scarce environment, our model cannot afford to be redundant. It must squeeze every drop of value from the features it learns to avoid overfitting and generalize effectively.
#
# This is the challenge that the **DenseNet (Densely Connected Convolutional Network)** architecture was designed to solve. It takes the idea of shortcuts to its logical conclusion. Instead of just adding a previous layer's output, DenseNet asks a powerful question: What if every layer was directly connected to every preceding layer?
#
# This is achieved by concatenating the feature maps from all previous layers and passing them as input to the current layer. This creates a dense "information highway" where features are explicitly preserved and accumulated throughout the network. This design encourages massive **feature reuse**, which makes the model highly **parameter-efficient** and provides an even stronger solution to the vanishing gradient problem. For our specific task, this architecture is an ideal choice, as its data-efficient nature is perfectly suited to learning from a limited number of samples.
#
# DenseNet is constructed from three main components:
#
# - **DenseLayer**: A single convolutional layer that produces a small, consistent set of new feature maps (referred to as the `growth_rate`).
# - **DenseBlock**: The heart of the architecture; a stack of `DenseLayers` where each layer's output is concatenated with all previous inputs.
# - **TransitionLayer**: Connects `DenseBlocks` and handles downsampling to control the feature map size.
#
# The `DenseLayer` is the fundamental building block of the DenseNet. Its design is focused on a single, powerful idea: instead of transforming and replacing information, each layer should add a small, new contribution to a collective bank of knowledge.
#
# To do this without becoming computationally expensive, the `DenseLayer` uses an efficient bottleneck strategy to generate a small number of new feature maps. The layer's defining characteristic is how it then integrates these new features with its input, ensuring that all prior information is preserved and carried forward. This process of accumulation is what forms the "information highway."

# %%
class DenseLayer(nn.Module):
    """A single dense layer module as described in the DenseNet architecture.

    This layer implements the bottleneck design, where a 1x1 convolution reduces
    the number of feature maps before a 3x3 convolution is applied. The output
    feature maps are then concatenated with the input feature maps.

    Args:
        in_channels (int): The number of **input channels**.
        growth_rate (int): The number of feature maps to produce (**k** in the paper).
        bn_size (int): The multiplicative factor for the number of bottleneck channels.
    """
    def __init__(self, in_channels, growth_rate=32, bn_size=4):
        super().__init__()

        # Bottleneck layer: 1x1 convolution for dimensionality reduction.
        self.dimension_reduction = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, bn_size * growth_rate, kernel_size=1, stride=1, bias=False)
            )

        # Feature extraction layer: 3x3 convolution to generate new features.
        self.feature_extraction = nn.Sequential(
            nn.BatchNorm2d(bn_size * growth_rate),
            nn.ReLU(inplace=True),
            nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)
            )

    def forward(self, x):
        """Defines the forward pass of the dense layer.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor after concatenating with the input.
        """
        # Pass the input through the bottleneck and feature extraction layers.
        new_features = self.dimension_reduction(x)
        new_features = self.feature_extraction(new_features)
        
        # Concatenate the new feature maps with the original input feature maps.
        concatenated_features = torch.cat((x, new_features), 1)

        return concatenated_features


# %% [markdown]
# The `DenseBlock` is the heart of the DenseNet. It acts as a smart container that stacks multiple `DenseLayer`-s, wiring them together in the signature "densely connected" pattern. If a DenseLayer is a single sentence contributing a new piece of information, the `DenseBlock` is the paragraph where these sentences are sequentially combined to build a complex idea.
#
# Within the block, the output of one layer, containing all prior features plus its new ones, becomes the direct input for the next. This leads to a systematic growth in the network's collective knowledge, making the feature maps progressively "thicker" as they flow through the block.

# %%
class DenseBlock(nn.Module):
    """A container for a sequence of DenseLayer modules.

    This class groups multiple DenseLayer instances to form a single "dense block"
    as described in the DenseNet architecture. Within the block, each layer
    receives the feature maps from all preceding layers as its input.

    Args:
        num_layers (int): The number of **DenseLayer** modules in the block.
        in_channels (int): The number of channels in the **input tensor**.
        growth_rate (int): The number of new channels produced by each DenseLayer.
        bn_size (int): The multiplicative factor for the bottleneck layer channels.
    """
    def __init__(self, num_layers, in_channels, growth_rate=32, bn_size=4):
        super().__init__()

        # Initialize a module list to hold all layers in the block.
        self.layers = nn.ModuleList()

        # Sequentially add DenseLayer modules to the block.
        for i in range(num_layers):
            # The input channels for each new layer is the initial number of channels
            # plus the accumulated growth from all previous layers.
            layer = DenseLayer(in_channels + i * growth_rate, growth_rate, bn_size)
            self.layers.append(layer)

    def forward(self, x):
        """Defines the forward pass for the DenseBlock.

        Args:
            x (torch.Tensor): The input tensor for the block.

        Returns:
            torch.Tensor: The output tensor after passing through all layers.
        """
        # The 'features' tensor holds the concatenated outputs from all layers.
        features = x
        
        # Pass the features through each dense layer in the block.
        for layer in self.layers:
            features = layer(features)
            
        return features


# %% [markdown]
# After a `DenseBlock` has diligently accumulated knowledge and created a large, detailed feature map, the `TransitionLayer` steps in to act as a crucial bridge to the next block. If a `DenseBlock` is a dense chapter packed with information, the `TransitionLayer` is the concise summary at the chapter's end, preparing the reader for the next part of the story.
#
# Its purpose is twofold: to **compress** the information (reduce the number of channels) to keep the model efficient, and to **downsample** (reduce the height and width), which helps the network learn more abstract, high-level patterns.

# %%
class TransitionLayer(nn.Module):
    """A transition layer used between two dense blocks in a DenseNet.

    This layer is responsible for reducing the number of channels (compression)
    via a 1x1 convolution and downsampling the spatial dimensions of the
    feature maps using average pooling.

    Args:
        in_channels (int): The number of channels in the **input tensor**.
        compression_factor (float): A factor between 0 and 1 to reduce the
                                    number of feature maps.
    """
    def __init__(self, in_channels, compression_factor=0.5):
        super().__init__()

        # Determine the number of output channels after applying compression.
        out_channels = int(in_channels * compression_factor)

        # The layer consists of batch normalization, a 1x1 convolution for channel
        # reduction, and average pooling for spatial downsampling.
        self.transition = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)
            )

    def forward(self, x):
        """Defines the forward pass for the transition layer.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The downsampled and compressed output tensor.
        """
        return self.transition(x)


# %% [markdown]
# The `DenseNet` class is the master architect that assembles all the building blocks you have seen, `DenseLayer`, `DenseBlock`, and `TransitionLayer`, into a complete, powerful network. This class is responsible for creating the network's stem, building the main body by correctly stacking and connecting the blocks, and adding the final classification head.

# %%
class DenseNet(nn.Module):
    """
    Implements the DenseNet architecture.

    Args:
        growth_rate (int): The number of feature maps each layer adds.
        block_config (tuple of ints): The number of layers in each dense block.
        num_init_features (int): The number of filters in the initial convolutional layer.
        bn_size (int): The multiplicative factor for the number of bottleneck channels.
        compression_factor (float): The factor by which to reduce the number of channels 
                                    in transition layers.
        num_classes (int): The number of output classes for the final classifier.
    """
    def __init__(self, growth_rate=32, block_config=(6, 12, 24, 16), num_init_features=64, bn_size=4, compression_factor=0.5, num_classes=1000):
        super().__init__()

        # Define the initial feature extraction block.
        self.features = self._get_initial_features(num_init_features)

        # Define the main body of the network with the corrected call.
        self.dense_blocks = self._get_dense_blocks(
            num_init_features,
            block_config,
            growth_rate,
            bn_size,
            compression_factor
            )

        # Define the final fully connected classification layer.
        self.classifier = nn.Linear(self.num_features, num_classes)

    def _get_initial_features(self, num_init_features):
        """
        Creates the initial convolutional block for feature extraction and downsampling.
        
        Args:
            num_init_features (int): The number of output channels for the first convolution.
            
        Returns:
            nn.Sequential: A sequential container for the initial layers.
        """
        # Create a sequential module for the initial layers.
        convolution_block = nn.Sequential(
            # 7x7 convolution with stride 2 for initial downsampling.
            nn.Conv2d(3, num_init_features, kernel_size=7, stride=2, padding=3, bias=False),
            # Batch normalization.
            nn.BatchNorm2d(num_init_features),
            # ReLU activation.
            nn.ReLU(inplace=True),
            # 3x3 max pooling with stride 2 for further downsampling.
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        
        return convolution_block

    def _get_dense_blocks(self, num_init_features, block_config, growth_rate, bn_size, compression_factor):
        """
        Constructs the sequence of dense blocks and transition layers.
        
        Args:
            num_init_features (int): The initial number of features.
            block_config (tuple of ints): The number of layers for each dense block.
            growth_rate (int): The growth rate for dense blocks.
            bn_size (int): The bottleneck size factor.
            compression_factor (float): The compression factor for transition layers.
            
        Returns:
            nn.ModuleList: A list containing the dense blocks, transition layers, 
                            and final classification head components.
        """
        # Create a ModuleList to store all network blocks.
        dense_blocks = nn.ModuleList()
        
        # Initialize the number of features.
        num_features = num_init_features

        # Iterate through the block configurations to build the network.
        for i, num_layers in enumerate(block_config):
            # Create a new DenseBlock.
            db = DenseBlock(num_layers=num_layers, in_channels=num_features, growth_rate=growth_rate, bn_size=bn_size)
            # Add the DenseBlock to the list.
            dense_blocks.append(db)

            # Update the number of features based on the growth rate.
            num_features = num_features + num_layers * growth_rate

            # Add a transition layer after each dense block, except for the last one.
            if i != len(block_config) - 1:
                transition = TransitionLayer(in_channels=num_features, compression_factor=compression_factor)
                # Add the transition layer to the list.
                dense_blocks.append(transition)
                # Update the number of features after compression.
                num_features = int(num_features * compression_factor)

        # Add the final batch normalization layer.
        dense_blocks.append(nn.BatchNorm2d(num_features))
        # Add the final ReLU activation.
        dense_blocks.append(nn.ReLU(inplace=True))
        # Add global average pooling to create a fixed-size feature vector.
        dense_blocks.append(nn.AdaptiveAvgPool2d((1, 1)))

        # Store the final number of features for the classifier layer.
        self.num_features = num_features

        return dense_blocks

    def forward(self, x):
        """
        Defines the forward pass of the DenseNet model.
        
        Args:
            x (torch.Tensor): The input tensor.
            
        Returns:
            torch.Tensor: The output logits from the classifier.
        """
        # Pass the input through the initial feature extractor.
        x = self.features(x)

        # Pass the features through each block in the main body.
        for block in self.dense_blocks:
            x = block(x)

        # Flatten the output tensor for the fully connected layer.
        x = torch.flatten(x, 1)

        # Pass the flattened features through the classifier.
        x = self.classifier(x)

        return x


# %% [markdown]
# Instantiate the `DenseNet` model setting the final output layer to match the 21 classes in your dataset.

# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# Instantiate the DenseNet model with its default configuration.
densenet = DenseNet(num_classes=len(class_names))
densenet = densenet.to(device)

print(densenet)


# %% [markdown]
# ## Train the model

# %% [markdown]
# The functions below handle the complete training and validation cycle using an efficient [16-bit mixed-precision](https://pytorch.org/blog/what-every-user-should-know-about-mixed-precision-training-in-pytorch/) strategy.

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
# Use Adam optimizer
optimizer = optim.Adam(densenet.parameters(), lr=0.001)
# Use CrossEntropyLoss as loss function
loss_function = nn.CrossEntropyLoss()
# Define the total number of full training cycles (epochs) to run.
epochs = 20
history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}

# Train and evaluate the model for the specified number of epochs
for epoch in range(epochs):
    start_time = datetime.now()
    accuracy, loss = train(densenet, loss_function, optimizer, train_dataloader, device)
    val_accuracy, val_loss = validation(densenet, loss_function, validation_dataloader, device)
    stop_time = datetime.now()

    history["accuracy"].append(accuracy)
    history["loss"].append(loss)
    history["val_accuracy"].append(val_accuracy)
    history["val_loss"].append(val_loss)

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - accuracy: {accuracy:.4f} - loss: {loss:.4f} - val_accuracy: {val_accuracy:.4f} - val_loss: {val_loss:.4f}")

# %% [markdown]
# When plotting the metrics, the learning curves confirm the analysis, showing the steady decrease in loss and the corresponding rise in accuracy across the training epochs. The training results are a clear testament to the power of the **DenseNet** architecture. Achieving a decent validation accuracy (>=75%) on a challenging 21-class dataset, with only 100 images per class and training from scratch, is a remarkable achievement.
#
# This strong performance is not a coincidence; it is a direct result of the design of DenseNet:
#
# - **Massive Feature Reuse**: On a data-scarce problem like this, a traditional network would struggle with overfitting. Our **DenseNet**, however, excelled because its architecture is inherently data-efficient. By concatenating feature maps from all preceding layers, the model is forced to reuse and build upon existing knowledge rather than re-learning features from scratch. It squeezes the maximum value out of every training sample.
# - **Strong Gradient Flow**: The dense "information highway" ensures that the learning signal (gradient) can flow directly and deeply through the network. This prevents the learning process from stalling and allows the entire model to train effectively.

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
# Visualizing predictions on individual images shows us not just that the model is working, but how it is performing on different classes. This is where we can see what our model gets right and, more importantly, where it might be making mistakes.

# %%
# Put the model in eval mode
densenet.eval()

indexes = np.random.choice(range(len(test_dataset)), size=16, replace=False)
samples = [test_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(10, 10))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0).to(device)
        y_pred = densenet(X).argmax(1).item()
        # Reverse the normalization to get back to [0, 1] range
        unnormalized_image = (sample[0] * std) + mean
        # Clip values to ensure they are strictly within [0, 1]
        unnormalized_image = torch.clamp(unnormalized_image, 0.0, 1.0)
        ax.imshow(unnormalized_image.permute(1, 2, 0), cmap="gray")
        ax.set_title(f"True: {class_names[sample[1]]} \nPred: {class_names[y_pred]}")
        ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# A **confusion matrix** will show us precisely which of the 21 classes the model mastered and which ones it found more challenging. This is where we can see if the model's feature reuse was effective enough to learn the subtle differences between visually similar categories, like different housing densities or types of infrastructure.

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for X_test, y_test in test_dataloader:
        X_test = X_test.to(device)
        y_test_ += y_test.tolist()
        y_pred = densenet(X_test).argmax(1)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, target_names=class_names, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=class_names, xticks_rotation="vertical")
plt.grid(False)
plt.show()

# %% [markdown]
# ## Feature extraction shorcut

# %% [markdown]
# Achieving high accuracy from scratch is a slow and computationally intensive process. After **20 epochs**, our model reached an impressive validation accuracy of around 75%. While this is a great result, it required significant training time.
#
# Fortunately, instead of starting from zero, we can benefit from feature extraction by using the [densenet121](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.densenet121.html) model directly from Torchvision models library, which has been trained on a massive dataset (like [ImageNet](https://en.wikipedia.org/wiki/ImageNet)). Since this model is already an expert at recognizing a vast library of visual features, we can **freeze** its pre-trained layers and simply replace the final **classifier head** with a new one suited for our 21 classes. By training only this small, new layer, we can achieve excellent results in just a few epochs.

# %%
# Instantiate the DenseNet-121 model from torchvision without its own pretrained weights.
pretrained_densenet = densenet121(weights='DEFAULT')

# If configured for transfer learning, freeze the parameters of the feature extractor.
# Iterate through all model parameters and disable gradient calculations.
for param in pretrained_densenet.parameters():
    param.requires_grad = False

# Replace the original classifier with a new, untrained linear layer.
# The new layer will have the correct number of output units for the new task.
# By default, its parameters will have requires_grad=True.
pretrained_densenet.classifier = nn.Linear(pretrained_densenet.classifier.in_features, len(class_names))

# %%
pretrained_densenet = pretrained_densenet.to(device)
print(pretrained_densenet)

# %% [markdown]
# ## Train the pretrained DenseNet

# %%
# Pass only the parameters of the new, trainable classifier head to the optimizer.
optimizer_pretrained = optim.Adam((p for p in pretrained_densenet.parameters() if p.requires_grad), lr=0.001)
# Use CrossEntropyLoss as loss function
loss_function = nn.CrossEntropyLoss()
# Set the number of training epochs. A small number is sufficient for feature extraction.
epochs = 10

history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}

# Train and evaluate the model for the specified number of epochs
for epoch in range(epochs):
    start_time = datetime.now()
    accuracy, loss = train(pretrained_densenet, loss_function, optimizer_pretrained, train_dataloader, device)
    val_accuracy, val_loss = validation(pretrained_densenet, loss_function, validation_dataloader, device)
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
# ## Evaluate the pretrained DenseNet

# %%
# Put the model in eval mode
densenet.eval()

indexes = np.random.choice(range(len(test_dataset)), size=16, replace=False)
samples = [test_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0).to(device)
        y_pred = pretrained_densenet(X).argmax(1).item()
        # Reverse the normalization to get back to [0, 1] range
        unnormalized_image = (sample[0] * std) + mean
        # Clip values to ensure they are strictly within [0, 1]
        unnormalized_image = torch.clamp(unnormalized_image, 0.0, 1.0)
        ax.imshow(unnormalized_image.permute(1, 2, 0), cmap="gray")
        ax.set_title(f"True: {class_names[sample[1]]} \nPred: {class_names[y_pred]}")
        ax.axis("off")

plt.tight_layout()
plt.show()

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for X_test, y_test in test_dataloader:
        X_test = X_test.to(device)
        y_test_ += y_test.tolist()
        y_pred = pretrained_densenet(X_test).argmax(1)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, target_names=class_names, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=class_names, xticks_rotation="vertical")
plt.grid(False)
plt.show()
