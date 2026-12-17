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
# # Visual Search

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-12.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Create a visual search engine for clothing recommendations.

# %% [markdown]
# A **visual search engine** is a search tool that allows users to find information using images or videos as input rather than text-based keywords. By leveraging **artificial intelligence** and **computer vision**, these systems analyze visual features like color, shape, and texture to identify objects, match products, or find similar images. This feature allows fashion customers to find products similar to an item they like, enhancing discoverability and potentially increasing sales.

# %% [markdown]
# ## Import libraries

# %%
import kagglehub
import os
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from torch import nn, optim
from datetime import datetime
from torchvision.models import mobilenet_v3_small
from torchinfo import summary
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# We'll be working with image data derived from the **clothing-dataset-small** collection, originally found [here](https://github.com/alexeygrigorev/clothing-dataset-small). For this assignment, a specific subset has been curated and organized into training and validation sets. This curated dataset presents a realistic scenario where we need to build a robust model from a moderately sized collection of images.
#
# We'll set up separate transformation pipelines for training (including augmentation to help the model generalize) and validation (only essential preprocessing).

# %%
# Download the dataset from Kaggle
kagglehub.dataset_download("abdelrahmansoltan98/clothing-dataset-small", output_dir="/tmp/clothing-dataset-small")

# Define the path to the root directory containing the dataset
dataset_path = "/tmp/clothing-dataset-small"

# IMAGENET dataset mean and std
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
mean_tensor = torch.tensor(mean).view(3, 1, 1)
std_tensor = torch.tensor(std).view(3, 1, 1)
# Define the target image size for resizing
image_size = (224, 224)
# Lambda function to unnormalize an image
unnormalize_image = lambda image: torch.clamp((image * std_tensor) + mean_tensor, 0, 1)

# Compose the transformations for training: resize, augment, then preprocess
train_transform = transforms.Compose([
    # Resize images to a consistent square size
    transforms.Resize(image_size),
    # Apply random horizontal flipping for data augmentation
    transforms.RandomHorizontalFlip(),
    # Apply random rotation (up to 10 degrees) for data augmentation
    transforms.RandomRotation(10),
    # Convert PIL images to PyTorch tensors
    transforms.ToTensor(),
    # Normalize the image with the mean and standard deviation
    transforms.Normalize(mean=mean, std=std)
])

# For validation and test: only resize and preprocess (no augmentation)
test_transform = transforms.Compose([
    # Resize images to the same consistent square size
    transforms.Resize(image_size),
    # Convert PIL images to PyTorch tensors
    transforms.ToTensor(),
    # Normalize the image with the mean and standard deviation
    transforms.Normalize(mean=mean, std=std)
])

# Load the training dataset from the 'sub_train_dataset' subdirectory
train_dataset = torchvision.datasets.ImageFolder(root=os.path.join(dataset_path, "train"), transform=train_transform)
# Load the validation dataset from the 'sub_validation_dataset' subdirectory
validation_dataset = torchvision.datasets.ImageFolder(root=os.path.join(dataset_path, "validation"), transform=test_transform)
# Load the test dataset from the 'sub_test_dataset' subdirectory
test_dataset = torchvision.datasets.ImageFolder(root=os.path.join(dataset_path, "test"), transform=test_transform)


# %% [markdown]
# Unlike standard classification where the model learns from single images and labels, a [Siamese Network](https://en.wikipedia.org/wiki/Siamese_neural_network) learns from **comparisons**. To teach it which fashion items are visually similar (belonging to the same category, in this simplified case) and which are dissimilar, we need to provide examples in a specific format: **triplets**.
#
# Each triplet consists of three images:
# - **Anchor**: An image of a fashion item (e.g., a specific t-shirt).
# - **Positive**: Another image from the same category as the anchor (e.g., a different t-shirt).
# - **Negative**: An image from a different category than the anchor (e.g., a pair of pants).
#
# By training on these triplets, the model learns to pull the anchor and positive embeddings closer together in the embedding space, while pushing the anchor and negative embeddings further apart. This process sculpts the embedding space, making it meaningful for visual search.
#
# We'll create a custom PyTorch `Dataset` called `TripleDataset` that generates these triplets on the fly from our existing fashion dataset.

# %%
class TripleDataset(Dataset):
    """
    A custom Dataset class that returns triplets of images (anchor, positive, negative).

    This class wraps a standard dataset and, for a given index, returns the 
    item at that index (anchor), a random item with the same label (positive),
    and a random item with a different label (negative).
    """
    def __init__(self, dataset):
        """
        Initializes the TripleDataset.

        Args:
            dataset: The base dataset (e.g., torchvision.datasets) 
                        which contains (data, label) pairs.
        """
        # Store the original dataset
        self.dataset = dataset

        # Get a list of all available labels
        self.labels = range(len(dataset.classes))

        # Create a mapping from labels to their corresponding indices in the dataset
        self.labels_to_indices = self._get_labels_to_indices()

    def __len__(self):
        """
        Returns the total number of items in the dataset.
        """
        # The length is the same as the original wrapped dataset
        return len(self.dataset)

    def _get_labels_to_indices(self):
        """
        Creates a dictionary mapping each label to a list of indices.
        
        Returns:
            A dictionary where keys are labels and values are lists of 
            indices in the dataset that have that label.
        """
        # Initialize an empty dictionary
        labels_to_indices = {}

        # Iterate over the entire dataset
        for idx, (_, label) in enumerate(self.dataset):
            # If the label is not yet in the dictionary, add it with an empty list
            if label not in labels_to_indices:
                labels_to_indices[label] = []
            # Append the current index to the list for its label
            labels_to_indices[label].append(idx)
        
        # Return the completed map
        return labels_to_indices
    

    def _get_positive_negative_indices(self, anchor_label):
        """
        Finds random indices for a positive and a negative sample.

        Args:
            anchor_label: The label of the anchor sample.

        Returns:
            A tuple (positive_index, negative_index).
        """
        # Get all indices for the anchor label
        positive_indices = self.labels_to_indices[anchor_label]
        # Randomly select one index from the list of positive indices
        positive_index = random.choice(positive_indices)

        # Get all indices for a negative label
        # Randomly choose a label that is different from the anchor label
        negative_label = random.choice([label for label in self.labels if label != anchor_label]) 
        
        # Get all indices for the chosen negative label
        negative_indices = self.labels_to_indices[negative_label]
        # Randomly select one index from the list of negative indices
        negative_index = random.choice(negative_indices)

        return positive_index, negative_index

    def __getitem__(self, idx):
        """
        Retrieves a triplet (anchor, positive, negative) for a given index.

        Args:
            idx: The index of the anchor item.

        Returns:
            A tuple containing the anchor image, positive image, and negative image.
        """
        # Get the anchor image and label
        anchor_image, anchor_label = self.dataset[idx]

        # Get positive and negative indices based on the anchor label
        positive_index, negative_index = self._get_positive_negative_indices(anchor_label)

        # Get a positive image (same label)
        positive_image, _ = self.dataset[positive_index]

        # Get a negative image (different label)
        negative_image, _ = self.dataset[negative_index]

        return anchor_image, positive_image, negative_image

# %%
# Instantiate the TripleDataset using the train and validation datasets
train_triple_dataset = TripleDataset(train_dataset)
validation_triple_dataset = TripleDataset(validation_dataset)

# Define the batch size for the DataLoaders
batch_size = 32
# Create a DataLoader for the training dataset, with shuffling enabled
train_triple_dataloader = DataLoader(train_triple_dataset, batch_size=batch_size, shuffle=True)
# Create a DataLoader for the validation dataset, without shuffling
validation_triple_dataloader = DataLoader(validation_triple_dataset, batch_size=batch_size)
# Create a DataLoader for the test dataset, without shuffling
test_dataloader = DataLoader(test_dataset, batch_size=batch_size)

print("Number of training samples:", len(train_triple_dataset))
print("Number of validation samples:", len(validation_triple_dataset))
print("Number of test samples:", len(test_dataset))
print("Image size:", tuple(train_triple_dataset[0][0].shape))

# %% [markdown]
# ## Visualize the dataset

# %%
indexes = np.random.choice(range(len(train_triple_dataset)), size=3, replace=False)
samples = [train_triple_dataset[index] for index in indexes]

fig, axs = plt.subplots(3, 3, figsize=(9, 9))
fig.suptitle('Random samples')

for i in range(len(samples)):
    for j, (image, title) in enumerate(zip(samples[i], ["Anchor", "Positive", "Negative"])):
        unnormalized_image = unnormalize_image(image)
        axs[i, j].imshow(unnormalized_image.permute(1, 2, 0))
        axs[i, j].set_title(title)
        axs[i, j].axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
plt.figure()
sns.countplot(x=train_dataset.targets, stat="percent", legend=False)
plt.xticks(range(len(train_dataset.classes)), train_dataset.classes, rotation=90)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()


# %% [markdown]
# ## Build the model

# %% [markdown]
# The core of the Siamese Network is the **encoder**. This is the part that takes an image and converts it into a meaningful numerical representation (an embedding). Instead of building an encoder from scratch, we'll leverage the [mobilenet_v3_small](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_small.html#torchvision.models.mobilenet_v3_small) pretrained model. This is a prime example of parameter sharing and modularity in action – the backbone learns general visual features, which are useful for both classification and similarity tasks.
#
# We'll wrap this backbone in a `SiameseEncoder` class. This wrapper adds a simple "representation head" consisting of an `AdaptiveAvgPool2d` layer followed by a `Flatten` layer. This head takes the 2D feature map produced by the backbone and converts it into a fixed size 1D vector – the final embedding.

# %%
class SiameseEncoder(nn.Module):
    """
    Implements an encoder module suitable for Siamese networks.

    This class takes a pre-defined backbone (feature extractor) and adds a
    representation head (pooling + flatten) to produce a fixed-size vector
    embedding for an input image.
    """
    def __init__(self, backbone):
        """
        Initializes the SiameseEncoder.

        Args:
            backbone (nn.Module): The convolutional neural network to use
                                    as the feature extractor.
        """
        # Initialize the parent nn.Module
        super().__init__()

        # Store the provided backbone model
        self.backbone = backbone

        # Define the representation head
        self.representation = nn.Sequential(
            # Apply adaptive average pooling to reduce spatial dimensions to 1x1
            # This makes the output size independent of the input image size (after backbone)
            nn.AdaptiveAvgPool2d(1),
            # Flatten the 1x1 feature map into a 1D vector
            nn.Flatten(),
        )

    def forward(self, x):
        """
        Defines the forward pass through the encoder.

        Args:
            x (torch.Tensor): The input tensor (e.g., a batch of images).

        Returns:
            torch.Tensor: The final 1D embedding vector for the input.
        """
        # 1. Extract features using the backbone
        features = self.backbone(x)
        # 2. Convert feature map to a fixed-size vector using the representation head
        representation = self.representation(features)
        
        # Return the resulting embedding vector
        return representation


# %% [markdown]
# Now we create the main `SiameseNetwork` class. This acts as a wrapper around our `siamese_encoder`. Its primary role during training is to take the three images of a triplet (anchor, positive, negative), pass *each* of them through the *same* `siamese_encoder` instance (ensuring shared weights), and return the three resulting embeddings.

# %%
class SiameseNetwork(nn.Module):
    """
    Implements the main Siamese Network structure.

    This network takes multiple inputs (anchor, positive, negative during training)
    and processes each through a shared `embedding_network` (the SiameseEncoder)
    to produce corresponding embeddings.
    """
    def __init__(self, embedding_network):
        """
        Initializes the SiameseNetwork.

        Args:
            embedding_network (nn.Module): The shared encoder network (e.g., SiameseEncoder)
                                            that generates embeddings from images.
        """
        # Initialize the parent nn.Module
        super().__init__()
        # Store the shared embedding network
        self.embedding_network = embedding_network

    def forward(self, anchor, positive, negative):
        """
        Defines the forward pass for training with image triplets.

        Args:
            anchor (torch.Tensor): The batch of anchor images.
            positive (torch.Tensor): The batch of positive images (same class as anchor).
            negative (torch.Tensor): The batch of negative images (different class from anchor).

        Returns:
            tuple: A tuple containing the embeddings for anchor, positive, and negative images.
                    (anchor_output, positive_output, negative_output)
        """
        # Process the anchor image through the embedding network
        anchor_output = self.embedding_network(anchor)
        # Process the positive image through the *same* embedding network (shared weights)
        positive_output = self.embedding_network(positive)
        # Process the negative image through the *same* embedding network (shared weights)
        negative_output = self.embedding_network(negative)

        # Return the generated embeddings
        return anchor_output, positive_output, negative_output

    def get_embedding(self, image):
        """
        Generates an embedding for a single input image. Used for inference/retrieval.

        Args:
            image (torch.Tensor): The input image tensor (should include batch dimension).

        Returns:
            torch.Tensor: The embedding vector for the image.
        """
        # Pass the single image through the embedding network
        return self.embedding_network(image)


# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# Load pretrained MobileNetV3 (Small variant for speed, or Large for accuracy)
mobilenet = mobilenet_v3_small(weights='DEFAULT')

# Create the Siamese Encoder instance
# Use the backbone from the MobileNetV3 model
siamese_encoder = SiameseEncoder(backbone=mobilenet.features)

# Instantiate the Siamese Network
siamese_network = SiameseNetwork(embedding_network=siamese_encoder)
siamese_network = siamese_network.to(device)

summary(siamese_network, input_size=[next(iter(train_triple_dataloader))[0].shape]*3)


# %% [markdown]
# ## Train the model

# %% [markdown]
# The `train` function focuses solely on minimizing the `TripletMarginLoss`. Unlike classification, the goal here isn't to achieve a specific accuracy during training, but rather to organize the embedding space effectively by pulling similar items (anchor, positive) closer and pushing dissimilar items (anchor, negative) apart. The decreasing loss value is our main indicator of progress. 

# %%
def train(model, loss_function, optimizer, dataloader, device):
    """
    Trains a PyTorch model for a single epoch.

    This function iterates over the training dataset, performs the forward and
    backward passes, and updates the model's weights. It also tracks the loss.
    """
    # Set the model to training mode (enables dropout, batch norm updates, etc.)
    model.train()
    # Get the number of batches in the dataloader
    number_batches = len(dataloader)
    # Initialize a running loss counter for the current epoch
    train_loss = 0

    # Iterate over batches of data from the dataloader
    for anchor, positive, negative in dataloader:
        # Move all tensors in the batch to the selected device
        anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
        # Clear any gradients from the previous iteration
        optimizer.zero_grad()
        # Perform a forward pass to get the model's outputs (embeddings)
        anchor_out, positive_out, negative_out = model(anchor, positive, negative)
        # Calculate the loss based on the model's outputs
        loss = loss_function(anchor_out, positive_out, negative_out)
        # Perform a backward pass to compute gradients
        loss.backward()
        # Update the model's weights using the optimizer
        optimizer.step()
        # Add the loss from the current batch to the running total
        train_loss += loss.item()

    # Calculate the average loss for the entire epoch
    train_loss /= number_batches

    return train_loss

def validation(model, loss_function, dataloader, device):
    """
    Evaluates the model's loss on a validation dataset.

    This function sets the model to evaluation mode, iterates through the validation data,
    and calculates the loss.
    """
    model.eval()
    number_batches = len(dataloader)
    validation_loss = 0

    with torch.no_grad():
        for anchor, positive, negative in dataloader:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            anchor_out, positive_out, negative_out = model(anchor, positive, negative)
            loss = loss_function(anchor_out, positive_out, negative_out)
            validation_loss += loss.item()

    validation_loss /= number_batches

    return validation_loss


# %% [markdown]
# Now, set up the final pieces needed for training:
#
# - **Loss Function**: We'll use `nn.TripletMarginLoss`. This loss function directly implements the core idea of Siamese training: it calculates the distances between the anchor positive pair ($d(A, P)$) and the anchor negative pair ($d(A, N)$) and penalizes the model if $d(A, P)$ is not smaller than $d(A, N)$ by at least a specified `margin`. The goal is $d(A, P) + margin < d(A, N)$.
# - **Optimizer**: `torch.optim.AdamW` is a good choice for optimizing the network's weights.

# %%
# Define the Triplet Margin Loss function
# margin=1.0: Enforces that the negative sample should be at least 1.0 distance unit farther than the positive sample
# p=2.0: Use Euclidean distance (L2 norm)
loss_function = nn.TripletMarginLoss(margin=1.0, p=2.0)

# Define the AdamW optimizer, passing the Siamese network's parameters and a learning rate
optimizer = optim.AdamW(siamese_network.parameters(), lr=0.001)

# The total number of epochs for training.
epochs = 5
history = {"loss": [], "val_loss": []}

for epoch in range(epochs):
    start_time = datetime.now()
    loss = train(siamese_network, loss_function, optimizer, train_triple_dataloader, device)
    val_loss = validation(siamese_network, loss_function, validation_triple_dataloader, device)
    stop_time = datetime.now()

    history["loss"].append(loss)
    history["val_loss"].append(val_loss)

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - loss: {loss:.4f} - val_loss: {val_loss:.4f}")

# %%
x_range = range(1, epochs + 1)

plt.figure()
plt.plot(x_range, history['loss'])
plt.plot(x_range, history['val_loss'])
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend(["Training", "Validation"])
plt.show()

# %% [markdown]
# ## Evaluate the model

# %% [markdown]
# With a trained Siamese network, you now have an encoder (`siamese_encoder`) capable of turning fashion images into meaningful embedding vectors. The final step is to use these embeddings to find similar items. This process typically involves:
#
# 1. **Selecting a Query Image**: Choose an image for which you want to find similar items.
# 2. **Generating Query Embedding**: Pass the query image through the trained siamese_encoder to get its embedding vector.
# 3. **Generating Catalog Embeddings**: Process all images in your product catalog (represented here by the test_dataset) through the siamese_encoder to create an embedding for each item. In a real system, these would be pre calculated and stored in a database for fast lookup.
# 4. **Calculating Distances**: Compute the distance (e.g., Euclidean distance) between the query embedding and all catalog embeddings.
# 5. **Ranking**: Sort the catalog items based on their distance to the query, from smallest (most similar) to largest (least similar).
# 6. **Retrieving Top Results**: Select the top N items with the smallest distances.

# %%
siamese_encoder.eval()
test_embeddings = []
test_images = []

with torch.no_grad():
    for image, _ in test_dataloader:
        test_images += image
        image = image.to(device)
        embedding = siamese_encoder.forward(image)
        test_embeddings += embedding.tolist()

test_embeddings = np.array(test_embeddings)

# %%
samples_size = 4
top_results = 3
indexes = np.random.choice(range(len(test_dataset)), size=samples_size, replace=False)

fig, axs = plt.subplots(samples_size, samples_size, figsize=(10, 10))
fig.suptitle('Random samples')

with torch.no_grad():
    for i in range(len(indexes)):
        # Calculate Euclidean distances from the target to all other embeddings
        distances = np.linalg.norm(test_embeddings - test_embeddings[indexes[i]], axis=1)
        # Get indices of the closest samples by sorting the distances
        # We slice from 1 to num_samples + 1 to exclude the target itself (which has distance 0)
        closest_indices = np.argsort(distances)[1 : top_results + 1]
        for j in range(len(indexes)):
            axs[i, j].axis('off')

            if j == 0:
                unnormalized_image = unnormalize_image(test_images[indexes[i]])
                axs[i, j].imshow(unnormalized_image.permute(1, 2, 0))
                axs[i, j].set_title("Query")
            else:
                unnormalized_image = unnormalize_image(test_images[closest_indices[j-1]])
                axs[i, j].imshow(unnormalized_image.permute(1, 2, 0))
                axs[i, j].set_title(f"Similar {j}")

plt.tight_layout()
plt.show()
