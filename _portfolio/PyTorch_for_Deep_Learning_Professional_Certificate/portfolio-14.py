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
# # From PyTorch to ONNX

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-14.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Convert a PyTorch model to the ONNX format to make it portable.

# %% [markdown]
# After investing significant effort to train a high-performing model, the next pivotal step is preparing it for deployment. In a real-world setting, our model needs to be efficient and capable of running on various platforms. However, a model is often a set of Python objects that only its native framework, like PyTorch, knows how to execute. This can make it incompatible with environments that cannot run Python or PyTorch directly, such as mobile apps or embedded devices.
#
# This is where [ONNX (Open Neural Network Exchange)](https://onnx.ai/) becomes essential. ONNX is an open standard designed to represent machine learning models, enabling them to be used across different frameworks and runtimes. By converting our model to the ONNX format, we make it **portable** and unlock a wide range of deployment possibilities.

# %% [markdown]
# ## Import libraries

# %%
import kagglehub
from torch.utils.data import random_split, DataLoader, Subset, Dataset
from torchvision.models import resnet18
from torchvision import transforms
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchinfo import summary
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import torch
import torchvision
import random
import onnxruntime as ort
from datetime import datetime
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# We'll use a subset of the [Fruit and Vegetable Disease (Healthy vs Rotten)](https://www.kaggle.com/datasets/muhammad0subhan/fruit-and-vegetable-disease-healthy-vs-rotten). This dataset is organized into 28 subdirectories, where each directory name serves as a class label. For this particular subset, each of the 28 classes will contain 200 images.

# %%
output_dir = "/tmp/fruit-and-vegetable-disease-healthy-vs-rotten"
kagglehub.dataset_download("muhammad0subhan/fruit-and-vegetable-disease-healthy-vs-rotten", output_dir=output_dir)

# Define the list of class names in a Python list.
classes = [
    'Apple (Healthy)', 'Apple (Rotten)', 'Banana (Healthy)', 'Banana (Rotten)',
    'Bellpepper (Healthy)', 'Bellpepper (Rotten)', 'Carrot (Healthy)', 'Carrot (Rotten)',
    'Cucumber (Healthy)', 'Cucumber (Rotten)', 'Grape (Healthy)', 'Grape (Rotten)',
    'Guava (Healthy)', 'Guava (Rotten)', 'Jujube (Healthy)', 'Jujube (Rotten)',
    'Mango (Healthy)', 'Mango (Rotten)', 'Orange (Healthy)', 'Orange (Rotten)',
    'Pomegranate (Healthy)', 'Pomegranate (Rotten)', 'Potato (Healthy)', 'Potato (Rotten)',
    'Strawberry (Healthy)', 'Strawberry (Rotten)', 'Tomato (Healthy)', 'Tomato (Rotten)'
    ]

# Define the path to the image dataset.
dataset_path = output_dir + "/Fruit And Vegetable Diseases Dataset"
# Load the full image dataset from the specified path.
dataset = torchvision.datasets.ImageFolder(root=dataset_path)

class_indices = defaultdict(list)

for idx, (_, label) in enumerate(dataset.samples):
    class_indices[label].append(idx)

samples_per_class = 200
selected_indices = []

for class_label in sorted(class_indices.keys()):
    indices = class_indices[class_label]
    random.shuffle(indices)  # Randomize order
    selected_indices.extend(indices[:samples_per_class])

# Create a subset with the first 200 samples for each class
dataset = Subset(dataset, selected_indices)

# Split the dataset into training, validation and test subsets.
train_dataset, validation_dataset, test_dataset = random_split(dataset, [0.8, 0.1, 0.1])

# ImageNet normalization parameters
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
mean_tensor = torch.tensor(mean).view(3, 1, 1)
std_tensor = torch.tensor(std).view(3, 1, 1)
# Lambda function to unnormalize an image
unnormalize_image = lambda image: torch.clamp((image * std_tensor) + mean_tensor, 0, 1)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
    ])

validation_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
    ])


# %%
class TransformedDataset(Dataset):
    """
    A custom dataset class that applies a given transformation to an existing dataset subset.
    """
    # Initialize the dataset and transformations.
    def __init__(self, subset, transform):
        # Store the data subset.
        self.subset = subset
        # Store the transformations.
        self.transform = transform
    
    # Return the size of the dataset.
    def __len__(self):
        return len(self.subset)

    # Get a single item from the dataset.
    def __getitem__(self, idx):
        # Retrieve an image and label from the subset.
        img, label = self.subset[idx]
        # Apply transform and return the image with its label.
        return self.transform(img), label


# %%
# Apply transformations to the subsets using the custom dataset.
train_dataset = TransformedDataset(train_dataset, train_transform)
validation_dataset = TransformedDataset(validation_dataset, validation_transform)
test_dataset = TransformedDataset(test_dataset, validation_transform)

# Create dataloaders to efficiently load the training, validation and test images in batches
batch_size = 32
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
validation_dataloader = DataLoader(validation_dataset, batch_size=batch_size)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size)

print("Number of training samples:", len(train_dataset))
print("Number of validation samples:", len(validation_dataset))
print("Number of test samples:", len(test_dataset))
print("Image size:", tuple(train_dataset[0][0].shape))

# %% [markdown]
# ## Visualize the dataset

# %%
indexes = random.sample(range(len(train_dataset)), k=16)
samples = [train_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

for ax, sample in zip(axs.flatten(), samples):
    unnormalized_image = unnormalize_image(sample[0])
    ax.imshow(unnormalized_image.permute(1, 2, 0))
    ax.set_title(f"{classes[sample[1]]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
labels = [label for _, label in dataset]

plt.figure()
sns.countplot(x=labels, stat="percent", legend=False)
plt.xticks(range(len(classes)), classes, rotation=90)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()

# %% [markdown]
# ## Build the model

# %% [markdown]
# Training a deep network from scratch on a small dataset like this (~4,500 images) risks poor performance. A more practical approach is to use a pre-trained model.
#
# [ResNet18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html) provides a significant head start by leveraging powerful visual features already learned from millions of images, which saves time and improves results. ResNet18 is an ideal choice because it balances strong performance with a small, efficient architecture, making it a reliable and practical option for deployment.

# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# Load a pre-trained ResNet18 model architecture
model = resnet18(weights='DEFAULT')

# Freeze all the parameters in the pre-trained layers.
for param in model.parameters():
    param.requires_grad = False

# Replace the final layer with a new, untrained fully-connected layer.
model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(device)

summary(model, input_size=next(iter(train_dataloader))[0].shape)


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


# %%
# Define the loss function.
loss_function = nn.CrossEntropyLoss()

# Initialize the optimizer for the classifier layer only.
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# Initialize a learning rate scheduler to reduce LR on plateau.
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)

epochs = 5
history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}

# Run the training loop to fine-tune the model on the dataset.
for epoch in range(epochs):
    start_time = datetime.now()
    accuracy, loss = train(model, loss_function, optimizer, train_dataloader, device)
    val_accuracy, val_loss = validation(model, loss_function, validation_dataloader, device)
    stop_time = datetime.now()

    history["accuracy"].append(accuracy)
    history["loss"].append(loss)
    history["val_accuracy"].append(val_accuracy)
    history["val_loss"].append(val_loss)

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - accuracy: {accuracy:.4f} - loss: {loss:.4f} - val_accuracy: {val_accuracy:.4f} - val_loss: {val_loss:.4f}")

# %%
x_range = range(1, epochs + 1)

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
# ## Export the model to the ONNX format

# %% [markdown]
# To solve the challenge of cross-platform compatibility, we will convert our model to the ONNX format. We will achieve this conversion using the [torch.onnx](https://docs.pytorch.org/docs/stable/onnx.html) module, specifically by calling its [export()](https://docs.pytorch.org/docs/stable/onnx.html#module-torch.onnx) function to capture the model's design and weights into a portable `.onnx` file.

# %%
# Set the model to evaluation mode (important first step)
model.eval()

# Create a dummy input tensor with the expected shape, which is necessary for the exporter to trace the model's architecture.
dummy_input = torch.randn(1, 3, 224, 224, device=device)

# Export the model to the ONNX format
torch.onnx.export(
    model,                          # The trained PyTorch model to be exported. 
    dummy_input,                    # A dummy input tensor with the expected shape for tracing. 
    "/tmp/fruit_veg_model.onnx",    # The name of the output .onnx file. 
    export_params=True,             # Exports the model's trained weights (parameters). 
    opset_version=11,               # The ONNX version to use. Using 11 to be compatible with TF
    do_constant_folding=True,       # An optimization that pre-computes constant expressions in the model. 
    input_names=['input'],          # Assigns a name to the model's input tensor for easier identification. 
    output_names=['output'],        # Assigns a name to the model's output tensor. 
    # Specifies which dimensions can vary in size, like the batch size. 
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )

# %%
# Load the ONNX model into an ONNX Runtime inference session
ort_session = ort.InferenceSession("/tmp/fruit_veg_model.onnx")

# Get the name of the model's input layer
input_name = ort_session.get_inputs()[0].name

# %% [markdown]
# ## Evaluate the model

# %% [markdown]
# Visualize the predictions against the true labels.

# %%
indexes = random.sample(range(len(test_dataset)), k=16)
samples = [test_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(10, 10))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0).to("cpu")
        # Run inference using the ONNX Runtime session and extract the predictions
        y_pred = ort_session.run(None, {input_name: X.numpy()})[0]
        unnormalized_image = unnormalize_image(sample[0])
        ax.imshow(unnormalized_image.permute(1, 2, 0))
        true_class = classes[sample[1]]
        pred_class = classes[y_pred.argmax(1).item()]
        ax.set_title(f"True: {true_class} \nPred: {pred_class}", color="green" if true_class == pred_class else "red")
        ax.axis("off")

plt.tight_layout()
plt.show()

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for X_test, y_test in test_dataloader:
        X_test = X_test.to("cpu")
        y_test_.extend(y_test.tolist())
        # Run inference using the ONNX Runtime session and extract the predictions
        y_pred = ort_session.run(None, {input_name: X_test.numpy()})[0].argmax(1)
        y_pred_.extend(y_pred.tolist())

print(classification_report(y_test_, y_pred_, target_names=classes, digits=4))

_, ax = plt.subplots(figsize=(10, 10))
ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=classes, xticks_rotation="vertical", ax=ax)
plt.grid(False)
plt.show()
