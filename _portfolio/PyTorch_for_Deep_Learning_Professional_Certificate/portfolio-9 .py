# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: PTfDL
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Tracking Environmental Change

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-9.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Identify significant changes in vegetation by comparing "Before" and "After" satellite images of a location.

# %% [markdown]
# We will build a [Siamese Network](https://en.wikipedia.org/wiki/Siamese_neural_network) to compare satellite images of the same location taken at different times. The goal is to detect significant changes in vegetation by analyzing "Before" and "After" image pairs. The model will be trained to understand similarity and create a powerful tool for monitoring our changing planet.

# %% [markdown]
# ## Import libraries

# %%
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torch import nn, optim
import torch
import os
from datetime import datetime
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from torchvision.models import efficientnet_b0
from sklearn.utils.class_weight import compute_class_weight
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")


# %% [markdown]
# ## Load the dataset

# %% [markdown]
# We will work with the [LEVIR-CD+](https://www.kaggle.com/datasets/mdrifaturrahman33/levir-cd-change-detection) dataset. While it was originally designed to track changes in buildings, we will creatively repurpose it to focus on a new metric: the change in greenery. 
#
# To tailor the dataset for this task, a custom script automated the curation process. The key steps performed were:
#
# - **Data Augmentation**: The original dataset mostly showed greenery loss due to new construction. To create more balanced examples of Positive and Negative change, the "Before" and "After" images in each pair were randomly swapped 50% of the time.
# - **Greenery Calculation**: The script analyzed each image by converting it to the **HSV (Hue, Saturation, Value)** colour space. It then counted every pixel that fell within a specific color range for green to calculate the total percentage of vegetation.
# - **Change Categorization**: Based on this simple count of green pixels, each pair was sorted using a 5% change threshold: **Positive** (≥5% gain), **Negative** (≥5% loss), or **No Change** (any change within the -5% to +5% range).
# - **Image Resizing**: As a final step in the script, all images were resized to **300x300 pixels** to create a more memory efficient dataset.
#
# This automated sorting process is not perfect, there are some noisy or miscategorized images. This presents a realistic industry challenge, and our goal remains the same: to build a robust model that can learn effectively from imperfect data.

# %% language="bash"
#
# if [ -e "/tmp/levir_cd_plus_simulated.zip" ]; then
#     echo "levir_cd_plus_simulated.zip already exists!"
# else
#     gdown 1Lctw0DDXia3jArmd_48g-vo1bCnEwKYM -O /tmp/
# fi
#
# unzip -qn /tmp/levir_cd_plus_simulated.zip -d /tmp/

# %% [markdown]
# We will work with pairs of images. The essential learning unit for our model are a "Before" image, an "After" image, and a label describing the change between them.
#
# To generate these pairs efficiently, the `ChangeDetectionDataset` class is designed for the following directory structure:
#
#     ./levir_cd_plus_simulated/
#     │
#     ├── Negative/
#     │   ├── After/
#     │   │   ├── train_1.png
#     │   │   └── ... (more 'after' images)
#     │   │
#     │   └── Before/
#     │       ├── train_1.png
#     │       └── ... (more 'before' images)
#     │
#     ├── No_Change/
#     │   ├── After/
#     │   │   ├── train_1.png
#     │   │   └── ... (more 'after' images)
#     │   │
#     │   └── Before/
#     │       ├── train_1.png
#     │       └── ... (more 'before' images)
#     │
#     └── Positive/
#         ├── After/
#         │   ├── train_1.png
#         │   └── ... (more 'after' images)
#         │
#         └── Before/
#             ├── train_1.png
#             └── ... (more 'before' images)
#
# This categorized structure allows the class to load a "Before" image, find its corresponding "After" image, and assign the correct label (`Positive`, `Negative`, or `No_Change`).

# %%
class ChangeDetectionDataset(Dataset):
    """
    A PyTorch Dataset for loading 'Before' and 'After' image pairs
    for a change detection task.

    This class scans a directory where subdirectories are named
    'Positive', 'Negative', and 'No_Change', each containing 'Before' and
    'After' subfolders with corresponding image pairs.
    """
    def __init__(self, base_dir, transform=None):
        """
        Initializes the dataset by scanning the data directory and organizing file paths.
        
        Args:
            base_dir (str): Path to the root directory which contains the
                            'Positive', 'Negative', and 'No_Change' folders.
            transform (callable, optional): PyTorch transforms to be applied to each image.
        """
        self.base_dir = base_dir
        self.transform = transform
        
        # Define a mapping from class names to integer labels for convenience.
        self.class_to_label = {'Positive': 0, 'Negative': 1, 'No_Change': 2}
        
        # Build the complete list of all available image pairs from the source directory.
        self.image_pairs = self._create_image_pairs()
        
        # Raise an error if the dataset directory is empty or improperly structured.
        if not self.image_pairs:
            raise RuntimeError(f"No valid image pairs found in {base_dir}. Check directory structure.")

    def _create_image_pairs(self):
        """Scans the directory to build a list of (before_path, after_path, label) tuples (one-time setup)."""
        image_pairs = []
        # Iterate through each change category ('Positive', 'Negative', 'No_Change').
        for class_name, label in self.class_to_label.items():
            class_dir = os.path.join(self.base_dir, class_name)
            before_dir = os.path.join(class_dir, 'Before')
            after_dir = os.path.join(class_dir, 'After')
            
            # Skip this category if its 'Before' directory does not exist.
            if not os.path.isdir(before_dir):
                continue

            # Iterate through all files in the 'Before' directory.
            for filename in os.listdir(before_dir):
                if filename.lower().endswith(('.png', '.jpg')):
                    # Construct the full paths for the 'Before' and corresponding 'After' images.
                    before_path = os.path.join(before_dir, filename)
                    after_path = os.path.join(after_dir, filename)
                    
                    # Add the pair to the list only if the corresponding 'After' image exists.
                    if os.path.exists(after_path):
                        image_pairs.append((before_path, after_path, label))
        return image_pairs

    def __len__(self):
        """Returns the total number of image pairs in the dataset."""
        return len(self.image_pairs)

    def __getitem__(self, idx):
        """
        Generates and returns one pair of images and its corresponding label.
        
        Args:
            idx (int): The index of the image pair to retrieve from the dataset.
            
        Returns:
            tuple: A tuple containing (before_img, after_img, label).
        """
        # Retrieve the file paths and label for the requested index.
        before_path, after_path, label = self.image_pairs[idx]
        
        # Load the 'before' and 'after' images from their respective paths.
        before_img = self._load_image(before_path)
        after_img = self._load_image(after_path)
            
        return before_img, after_img, label
        
    def _load_image(self, path):
        """
        Helper function to robustly load a single image from a given path.

        Args:
            path (str): The file path of the image to load.

        Returns:
            The loaded and transformed image, typically a torch.Tensor.
        """
        # Use a context manager to ensure the file is properly closed after loading.
        with Image.open(path) as img:
            # Ensure the image is in RGB format, as many networks expect 3 channels.
            image = img.convert("RGB")
            # Apply any specified transformations (e.g., resizing, tensor conversion).
            if self.transform:
                image = self.transform(image)
        return image


class TransformedChangeSubset(Dataset):
    """"Define an internal wrapper class to apply a specific transform to a dataset subset."""
    def __init__(self, subset, transform):
        # Store the subset of data (e.g., from random_split).
        self.subset = subset
        # Store the transformations to be applied to this specific subset.
        self.transform = transform
    
    def __getitem__(self, index):
        # Retrieve the untransformed data item from the original subset.
        before_img, after_img, label = self.subset[index]
        
        # Apply the specified transformations to both images if a transform is provided.
        if self.transform:
            before_img = self.transform(before_img)
            after_img = self.transform(after_img)
        
        return before_img, after_img, label
        
    def __len__(self):
        # Return the total number of items in the subset.
        return len(self.subset)


# %% [markdown]
# Because we will be using a model that was pre-trained on the ImageNet dataset, it is essential to normalize our images using the standard [ImageNet](https://en.wikipedia.org/wiki/ImageNet) mean and std values. We will split the full dataset into an 80% training set, a 10% validation set and a 10% test set. Finally, we will prepare the final `DataLoaders` for each set to handle batching and shuffling.

# %%
# Initialize the full dataset object. 
full_dataset = ChangeDetectionDataset("/tmp/levir_cd_plus_simulated/")

# ImageNet normalization statistics
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

# Transformations for the training set (with augmentation)
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

# Transformations for test/validation set (no augmentation)
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

# Perform a random split of the original dataset into three subsets.
train_subset, validation_subset, test_subset = random_split(full_dataset, [0.8, 0.1, 0.1])

# Wrap each new subset with its corresponding transformation pipeline.
train_dataset = TransformedChangeSubset(train_subset, train_transform)
validation_dataset = TransformedChangeSubset(validation_subset, test_transform)
test_dataset = TransformedChangeSubset(test_subset, test_transform)

# Create a DataLoader for the training set.
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
# Create a DataLoader for the validation set.
validation_dataloader = DataLoader(validation_dataset, batch_size=32)
# Create a DataLoader for the test set.
test_dataloader = DataLoader(test_dataset, batch_size=32)

print("Number of training samples:", len(train_dataset))
print("Number of validation samples:", len(validation_dataset))
print("Number of test samples:", len(test_dataset))
print("Image size:", tuple(train_dataset[0][0].shape))

# %% [markdown]
# ## Visualize the dataset

# %% [markdown]
# Since the training data uses augmentations like random rotation and flipping, the images will appear transformed.

# %%
# Visualize some samples from the training set. 
indexes = np.random.choice(range(len(train_dataset)), size=4, replace=False)
samples = [train_dataset[index] for index in indexes]
classes = ['Positive', 'Negative', 'No_Change']
# ImageNet normalization parameters
mean_tensor = torch.tensor(mean).view(3, 1, 1)
std_tensor = torch.tensor(std).view(3, 1, 1)

fig, axs = plt.subplots(4, 2, figsize=(5, 10))
fig.suptitle('Random samples')

for i, sample in enumerate(samples):
    for j, image in enumerate(sample[:2]):
        # Reverse the normalization to get back to [0, 1] range
        unnormalized_image = (image * std_tensor) + mean_tensor
        # Clip values to ensure they are strictly within [0, 1]
        unnormalized_image = torch.clamp(unnormalized_image, 0, 1)
        axs[i, j].imshow(unnormalized_image.permute(1, 2, 0))
        axs[i, j].axis("off")

        if j == 0:
            axs[i, j].set_title("Before")
        else:
            axs[i, j].set_title(f"After \n{classes[sample[2]]}")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
_, _, targets = zip(*train_dataset)
labels, sizes = np.unique(targets, return_counts=True)
classes = ['Positive', 'Negative', 'No_Change']

fig, ax = plt.subplots()
ax.pie(sizes, textprops={'color': "w", 'fontsize': '12'}, autopct=lambda pct: "{:.2f}%\n({:d})".format(pct, round(pct/100 * sum(sizes))))
ax.legend([f"{label} ({classes[label]})" for label in labels])
ax.set_title("Class")
plt.show()


# %% [markdown]
# ## Build the Siamese Network

# %% [markdown]
# We will now create the main `SiameseNetwork` class. This class acts as a high level wrapper, and its design is centered around modularity.
#
# - **Interchangeable Backbone**: The class is built to accept any embedding network we provide.
# - **Flexible Inputs**: This modular design also applies to the data it can process. The `forward` method is built to handle **Pairs**, by taking two images and returning two embeddings. 

# %%
class SiameseNetwork(nn.Module):
    """
    A flexible Siamese Network that can process triplets.

    This network uses a shared backbone (embedding network) to generate feature
    vectors (embeddings) for multiple input images simultaneously.

    Attributes:
        embedding_network (nn.Module): The shared backbone network.
    """
    def __init__(self, embedding_network):
        """
        Initializes the Siamese Network.
        
        Args:
            embedding_network (nn.Module): The backbone network that generates embeddings.
        """
        # Initialize the parent nn.Module class.
        super().__init__()
        # Store the shared backbone model.
        self.embedding_network = embedding_network
        
    def forward(self, *inputs):
        """
        Processes a triplet of images through the embedding network.

        Args:
            inputs: A sequence of input tensors (anchor, positive, negative).
        
        Returns:
            tuple: A tuple of output embedding tensors.
        """
        # Unpack the pair inputs.
        img1, img2 = inputs
        
        # Generate embeddings for both images using the shared backbone.
        output1 = self.embedding_network(img1)
        output2 = self.embedding_network(img2)
        
        return output1, output2
    
    def get_embedding(self, image):
        """
        Generates a single embedding for a given image.
        
        Args:
            image (torch.Tensor): A single image tensor.

        Returns:
            torch.Tensor: The resulting embedding vector.
        """
        # Pass the single image through the backbone to get its embedding.
        return self.embedding_network(image)


# %% [markdown]
# We will use a powerful, pre-trained [EfficientNet](https://docs.pytorch.org/vision/main/models/efficientnet.html) model. We will load the pre-trained weights and prepare the model for **fine-tuning**, where all of its layers will be trained. We will replace the model's final classifier head. Instead of swapping it for a layer with a set number of classes, we will replace it with a linear layer that outputs a vector of our desired **embedding dimension**.

# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# Create the EfficientNet-based embedding network
efficientnet_embedding = efficientnet_b0(weights='DEFAULT')
# Modify the final classification layer to produce an embedding.
# Replace the layer with a new linear layer of the desired embedding dimension.
efficientnet_embedding.classifier[1] = nn.Linear(efficientnet_embedding.classifier[1].in_features, 128)

# Create the main Siamese network model, using the embedding network
siamese_network = SiameseNetwork(embedding_network=efficientnet_embedding)

siamese_network = siamese_network.to(device)
print(siamese_network)


# %% [markdown]
# ## Create a custom loss function

# %% [markdown]
# The `WeightedContrastiveLoss` class is based on the principles of **Contrastive Loss**, which is designed specifically for learning from pairs. It elegantly adapts our three class problem (`Positive`, `Negative`, `No_Change`) into a binary similarity task:
#
# - **Similar Pairs** (labeled as `No_Change`): For these pairs, the loss function encourages the model to produce embeddings that are extremely close together, minimizing their distance.
# - **Dissimilar Pairs** (labeled as `Positive` or `Negative`): For these pairs, the loss function demands a clear separation. It pushes their embeddings far apart by enforcing a minimum margin.
#
# The most important component, however, is the "Weighted" aspect. The final loss calculated for each pair is multiplied by the class weight. This ensures that a mistake made on a rare class (like `Positive` change) is penalized more heavily, compelling our model to learn to detect these infrequent but important events effectively.
#
# **Why did we go to the trouble of preparing a dataset with three classes (`Positive`, `Negative`, `No_Change`), only to use a loss function that simplifies this into a binary problem ("Change" vs. "No Change")?**
#
# This is a deliberate and powerful strategy. The loss function works in two stages. First, it simplifies the comparison to a binary one: is the pair _similar_ (`No_Change`) or _dissimilar_ (`Positive` or `Negative`)? After calculating a preliminary loss based on this, it looks back at the **original three class label** and applies the specific weight for that class. So, a `Positive` pair's loss is scaled by the `Positive` weight, and a `Negative` pair's loss is scaled by the `Negative` weight.
#
# By doing this, we are not teaching the model to be a **classifier** that sorts image pairs into three rigid buckets. Instead, we are teaching it to be a **distance metric**, like a very intelligent ruler. The output is not a simple category, but a meaningful **distance score**. A small distance means "no change," and a large distance means "significant change."

# %%
class WeightedContrastiveLoss(nn.Module):
    """
    A contrastive loss function that incorporates class weights to handle imbalance.
    
    It adapts a multi-class problem into a binary similarity problem where
    'No_Change' is 'similar' and 'Positive'/'Negative' are 'dissimilar'.
    """
    def __init__(self, device, margin=1.0, class_weights=None):
        """
        Initializes the weighted contrastive loss function.
        
        Args:
            device (torch.device): The device to move class weights to.
            margin (float): The margin for dissimilar pairs.
            class_weights (torch.Tensor, optional): A tensor of weights for each class.
                                                    Shape: (num_classes,).
        """
        super().__init__()
        self.margin = margin
        self.device = device
        
        # Move weights to the correct device once during initialization for efficiency.
        if class_weights is not None:
            self.class_weights = class_weights.to(self.device)
        else:
            self.class_weights = None

    def forward(self, output1, output2, label):
        """
        Computes the weighted contrastive loss for a batch of embeddings.

        Args:
            output1 (torch.Tensor): Embeddings for the first set of images.
            output2 (torch.Tensor): Embeddings for the second set of images.
            label (torch.Tensor): The multi-class labels (0, 1, or 2) from the dataset.
        """
        # Calculate the pairwise Euclidean distance between the output embeddings.
        distances = nn.functional.pairwise_distance(output1, output2)
        
        # Convert multi-class labels (0, 1, 2) to binary similarity labels (1, 1, 0).
        # A label of 2 ('No_Change') is considered similar (0), others are dissimilar (1).
        binary_label = (label != 2).float()

        # Calculate the contrastive loss for each sample in the batch.
        loss_per_sample = (
            # Loss for similar pairs aims to minimize the distance.
            (1 - binary_label) * distances.pow(2) +
            # Loss for dissimilar pairs aims to make the distance larger than the margin.
            binary_label * torch.clamp(self.margin - distances, min=0).pow(2)
        )

        # Apply class-specific weights to the loss if they are provided.
        if self.class_weights is not None:
            # Gather the correct weight for each sample using its original multi-class label.
            weights = self.class_weights[label.long()]
            
            # Multiply each sample's loss by its corresponding class weight.
            loss_per_sample = loss_per_sample * weights
            
        # Return the mean of the (potentially weighted) losses for the batch.
        return loss_per_sample.mean()


# %% [markdown]
# Handling class imbalance is an **essential** step. Our dataset is divided into three distinct classes (`Positive`, `Negative`, `No_Change`) that have a different number of examples. If we ignore this, the model will become biased towards the most common class and will perform poorly on the rare but important change events. By calculating and using class weights, we force the model to pay more attention to the under represented classes, leading to a more balanced and useful result.

# %%
# Extract the ground truth labels for the training samples from the original full dataset.
train_labels = [full_dataset.image_pairs[i][2] for i in train_dataset.subset.indices]

# Use scikit-learn's utility to compute weights that balance the classes.
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(train_labels), y=train_labels)

# Convert the NumPy array of weights into a PyTorch tensor.
weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

# Initialize the custom weighted contrastive loss function with the calculated class weights.
contrastive_loss = WeightedContrastiveLoss(margin=2.0, class_weights=weights_tensor, device=device)


# %% [markdown]
# ## Train the model

# %% [markdown]
# We first let the model train to create the best possible embedding space. Only after training is complete we will perform a separate evaluation to find the data driven optimal threshold that yields the best performance. While this means we do not predefine the final threshold value, separating the act of learning features from making a final decision often leads to a more robust result.
#
# Here's a breakdown of how the functions works:
#
# - **Training on Pairs**: For each step in a training epoch, the function feeds the model a batch of ("Before" image, "After" image, label) pairs. It generates two embeddings and uses the `WeightedContrastiveLoss` to calculate the loss and update the model's weights.
# - **Validating on Loss**: The function's sole purpose in the validation phase is to measure the average loss on the validation set.

# %%
def train(model, loss_function, optimizer, dataloader, device):
    """
    Trains a PyTorch model for a single epoch.

    This function iterates over the training dataset, performs the forward and
    backward passes, and updates the model's weights. It also tracks and
    prints the loss at specified intervals.
    """
    # Set the model to training mode
    model.train()

    number_batches = len(dataloader)
    # Initialize tracker for the entire epoch's loss
    train_loss = 0

    for before_imgs, after_imgs, labels in dataloader:
        # Move the current batch of data to the specified device
        before_imgs, after_imgs, labels = before_imgs.to(device), after_imgs.to(device), labels.to(device)

        # Clear any gradients from the previous iteration
        optimizer.zero_grad()

        # Perform a forward pass to get model predictions
        before_emb, after_emb = model(before_imgs, after_imgs)

        # Calculate the loss for the current batch
        loss = loss_function(before_emb, after_emb, labels)

        # Perform backpropagation to compute gradients
        loss.backward()

        # Update the model's weights based on the computed gradients
        optimizer.step()

        # Accumulate the loss for tracking and reporting
        train_loss += loss.item()
    
    train_loss /= number_batches

    return train_loss

def validation(model, loss_function, dataloader, device):
    """
    Evaluates the model's accuracy on a validation dataset.

    This function sets the model to evaluation mode, iterates through the validation data,
    and calculates the percentage of correct predictions.
    """
    model.eval()
    number_batches = len(dataloader)
    validation_loss = 0

    with torch.no_grad():
        for before_imgs, after_imgs, labels in dataloader:
            before_imgs, after_imgs, labels = before_imgs.to(device), after_imgs.to(device), labels.to(device)
            before_emb, after_emb = model(before_imgs, after_imgs)
            loss = loss_function(before_emb, after_emb, labels)
            validation_loss += loss.item()

    validation_loss /= number_batches

    return validation_loss


# %% [markdown]
# We'll use a dynamic learning rate scheduler that can adapt to the model's performance during training. The `ReduceLROnPlateau` scheduler will monitor the validation loss and automatically reduce the learning rate when it stops improving.

# %%
# Initialize the AdamW optimizer for the new EfficientNet-based model
optimizer = optim.AdamW(siamese_network.parameters(), lr=1e-3)

# Initialize the new, more flexible scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',      # Reduce LR when the validation loss stops decreasing
    factor=0.2,      # New LR = LR * factor
    patience=2,      # Wait 2 epochs with no improvement before reducing LR
)

# The total number of epochs for training.
epochs = 10
history = {"loss": [], "val_loss": []}

# Train and evaluate the model for the specified number of epochs
for epoch in range(epochs):
    start_time = datetime.now()
    loss = train(siamese_network, contrastive_loss, optimizer, train_dataloader, device)
    val_loss = validation(siamese_network, contrastive_loss, validation_dataloader, device)
    scheduler.step(val_loss)
    stop_time = datetime.now()

    history["loss"].append(loss)
    history["val_loss"].append(val_loss)

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - loss: {loss:.4f} - val_loss: {val_loss:.4f}")

# %%
x_range = [i + 1 for i in range(epochs)]

plt.figure()
plt.plot(x_range, history['loss'])
plt.plot(x_range, history['val_loss'])
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend(["Training", "Validation"])
plt.show()


# %% [markdown]
# Finally, we will analyze all the distances our trained model produces for the validation set and find the single **optimal distance threshold** that best separates "Change" from "No Change" pairs.
#
# Here is a summary of its methodical approach:
# - Collect All Distances and Labels
# - Test Candidate Thresholds
# - Calculate Accuracy for Each Threshold
# - Identify and Return the Best Threshold
#
# This process will give us the optimal decision boundary for this model, which we can then use to make predictions on new data.

# %%
def get_optimal_theshold(model, dataloader, device):
    """
    Evaluates a trained model on a dataset to find and return the
    best-performing distance threshold.

    This function first runs the entire dataset through the model to collect
    all embedding distances and corresponding labels. It then iterates through a
    range of possible thresholds to find the one that yields the highest
    binary classification accuracy for 'Change' vs. 'No Change'.
    """
    model.eval()
    all_distances = []
    all_labels = []

    with torch.no_grad():
        for before_imgs, after_imgs, labels in dataloader:
            before_imgs, after_imgs, labels = before_imgs.to(device), after_imgs.to(device), labels.to(device)
            before_emb, after_emb = model(before_imgs, after_imgs)
            # Calculate and store distances and labels for later analysis.
            distances = nn.functional.pairwise_distance(before_emb, after_emb)
            all_distances += distances.tolist()
            all_labels += labels.tolist()

    # Initialize variables to track the best performing threshold.
    best_accuracy = 0.0
    best_threshold = 0.0
    # Generate a range of potential thresholds to test across the observed distance range.
    thresholds = np.linspace(np.min(all_distances), np.max(all_distances), num=100)

    # Iterate through each candidate to find the one that maximizes accuracy.
    for t in thresholds:
        # Predict 1 ('Change') if distance is greater than the threshold, otherwise 0 ('No Change').
        preds = (np.array(all_distances) > t)
        # Ground truth is 1 ('Change') if the label is not 2, otherwise 0 ('No Change').
        ground_truth = (np.array(all_labels) != 2)
        # print(preds, ground_truth)
        accuracy = np.mean(preds == ground_truth)

        # Update the best threshold if the current one yields higher accuracy.
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = t

    return best_threshold

optimal_theshold = get_optimal_theshold(siamese_network, validation_dataloader, device)
print(f"Optimal Threshold: {optimal_theshold}")

# %% [markdown]
# ## Evaluate the model

# %%
# Put the model in eval mode
siamese_network.eval()

indexes = np.random.choice(range(len(test_dataset)), size=4, replace=False)
samples = [test_dataset[index] for index in indexes]
classes = ["No change", "Change"]

fig, axs = plt.subplots(4, 2, figsize=(5, 10))
fig.suptitle('Random samples')

with torch.no_grad():
    for i, (before_img, after_img, label) in enumerate(samples):
        before_emb, after_emb = siamese_network(before_img.unsqueeze(0).to(device), after_img.unsqueeze(0).to(device))
        distance = nn.functional.pairwise_distance(before_emb, after_emb)
        y_test = int(label != 2)
        y_pred = int(distance > optimal_theshold)

        for j, image in enumerate([before_img, after_img]):
            if j == 0:
                axs[i, j].set_title("Before")
            else:
                axs[i, j].set_title(f"After \nTrue: {classes[y_pred]} \nPred:{classes[y_test]}")
            
            # Reverse the normalization to get back to [0, 1] range
            unnormalized_image = (image * std_tensor) + mean_tensor
            # Clip values to ensure they are strictly within [0, 1]
            unnormalized_image = torch.clamp(unnormalized_image, 0, 1)
            axs[i, j].imshow(unnormalized_image.permute(1, 2, 0))
            axs[i, j].axis("off")

plt.tight_layout()
plt.show()

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for before_imgs, after_imgs, labels in test_dataloader:
        before_imgs, after_imgs, labels = before_imgs.to(device), after_imgs.to(device), labels.to(device)
        before_embs, after_embs = siamese_network(before_imgs, after_imgs)
        distances = nn.functional.pairwise_distance(before_embs, after_embs)
        y_test_ += (labels != 2).tolist()
        y_pred_ += (distances > optimal_theshold).tolist()

print(classification_report(y_test_, y_pred_, target_names=classes, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=classes)
plt.grid(False)
plt.show()
