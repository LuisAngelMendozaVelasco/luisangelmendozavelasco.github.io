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
# # Pneumonia Diagnostic Assistant

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-8.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Build an AI tool to assist clinicians with pneumonia diagnosis.

# %% [markdown]
# The true power of artificial intelligence is demonstrated when it is applied to solve complex, meaningful problems. Our mission is to engineer the core deep learning engine for an AI powered diagnostic assistant.

# %% [markdown]
# ## Import libraries

# %%
import kagglehub
from torchvision import transforms
import torchvision
from torch.utils.data import DataLoader, random_split
from torchvision.models import resnet18
from torch import nn, optim
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping
from torchmetrics.classification import Accuracy
from lightning.pytorch.callbacks import Callback
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")
torch.set_float32_matmul_precision('medium')


# %% [markdown]
# ## Load the dataset

# %% [markdown]
# We will work with the [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), a valuable collection of medical imagery. This dataset consists of chest X-ray images sourced from retrospective studies of pediatric patients aged one to five years at the Guangzhou Women and Children’s Medical Center.
#
# The original dataset only identified images as `NORMAL` or `PNEUMONIA`. In the version we will use, the `PNEUMONIA` class has been split into two distinct categories: `BACTERIAL_PNEUMONIA` and `VIRAL_PNEUMONIA`. This change provides a more detailed diagnostic task, allowing our model to learn the subtle differences between the two types of infection.
#
# The data is organized into train and test directories, with subdirectories for each of the three classes. We will see the following structure:
#
# ```
# ./chest_xray/
# │
# ├── train/
# │   ├── NORMAL/
# │   │   ├── IM-0001-0001.jpeg
# │   │   └── ...
# │   │
# │   ├── BACTERIAL_PNEUMONIA/
# │   │   ├── person1_bacteria_1.jpeg
# │   │   └── ...
# │   │
# │   └── VIRAL_PNEUMONIA/
# │       ├── person140_virus_284.jpeg
# │       └── ...
# │
# └── test/
#     ├── NORMAL/
#     │   ├── IM-0001-0001.jpeg
#     │   └── ...
#     │
#     ├── BACTERIAL_PNEUMONIA/
#     │   ├── person1946_bacteria_4874.jpeg
#     │   └── ...
#     │
#     └── VIRAL_PNEUMONIA/
#         ├── person16_virus_44.jpeg
#         └── ...
# ```
#
# We will create a [LightningDataModule](https://lightning.ai/docs/pytorch/stable/reference/data/datamodule) which acts as the organizational backbone for our entire data pipeline. It encapsulates all data related logic, from loading and splitting to transforming and batching, into a single, reusable class. This practice keeps our main model code clean and ensures your data handling is reproducible.

# %%
class ChestXRayDataModule(L.LightningDataModule):
    """
    A LightningDataModule encapsulates all the steps involved in preparing data
    for a PyTorch model.
    """
    def __init__(self, data_dir, batch_size=64):
        """
        Initializes the DataModule and stores key parameters.

        Args:
            data_dir (str): Directory where the data is stored.
            batch_size (int): Number of samples per batch in the DataLoader.
        """
        super().__init__()
        self.save_hyperparameters()
        
        # Store the constructor arguments as instance attributes.
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size

    def prepare_data(self):
        """Download and prepare the dataset."""
        # Download the dataset from Kaggle
        kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia", output_dir=str(self.data_dir))

        # Split PNEUMONIA class into BACTERIAL_PNEUMONIA and VIRAL_PNEUMONIA classes
        if not (self.data_dir / "chest_xray" / "train" / "VIRAL_PNEUMONIA").exists():
            self._split_pneumonia_classes()
    
    def _split_pneumonia_classes(self):
        """Helper method to organize pneumonia classes by type."""
        base_path = self.data_dir / "chest_xray"

        for folder in ["train", "test"]:
            old_directory = base_path / folder / "PNEUMONIA"
            bacterial_dir = base_path / folder / "BACTERIAL_PNEUMONIA"
            viral_dir = base_path / folder / "VIRAL_PNEUMONIA"
            
            bacterial_dir.mkdir(parents=True, exist_ok=True)
            viral_dir.mkdir(parents=True, exist_ok=True)
            
            for filename in old_directory.iterdir():
                if "virus" in filename.name.lower():
                    filename.rename(viral_dir / filename.name)
                else:
                    filename.rename(bacterial_dir / filename.name)
            
            # Remove empty PNEUMONIA directory
            old_directory.rmdir()

    def setup(self, stage):
        """
        Assigns the train, validation and test datasets.

        Args:
        stage (str): The stage of training (e.g., 'fit', 'test').
        """
        # Size to resize images to
        image_size = (224, 224)
        # ImageNet normalization for ResNet-18
        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]
        # Use generator with seed for reproducibility
        generator = torch.Generator().manual_seed(42)
        base_path = self.data_dir / "chest_xray"

        # Define the series of transformations to be applied to the training images.
        train_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            # Perform a random affine transformation: shifting and scaling the image.
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            # Normalize the tensor image with the standard mean values of the ImageNet dataset
            transforms.Normalize(imagenet_mean, imagenet_std)
        ])

        # Define the transformations for the validation images.
        val_test_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            # Normalize the tensor image with the standard mean values of the ImageNet dataset
            transforms.Normalize(imagenet_mean, imagenet_std)
        ])

        if stage == "fit":
            # Create the training and validation datasets from the image folders.
            self.dataset_train = torchvision.datasets.ImageFolder(base_path / "train", train_transform)
            _, self.dataset_validation = random_split(torchvision.datasets.ImageFolder(base_path / "test", val_test_transform),
                                                        [0.5, 0.5],
                                                        generator=generator)

        if stage == "predict":
            # Create the test dataset from the image folders.
            self.dataset_test, _ = random_split(torchvision.datasets.ImageFolder(base_path / "test", val_test_transform),
                                                [0.5, 0.5],
                                                generator=generator)

    def train_dataloader(self):
        """Returns the DataLoader for the training set."""
        return DataLoader(self.dataset_train, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        """Returns the DataLoader for the validation set."""
        return DataLoader(self.dataset_validation, batch_size=self.batch_size)

    def predict_dataloader(self):
        """Returns the DataLoader for the test set."""
        return DataLoader(self.dataset_test, batch_size=self.batch_size)


# %%
# Instantiate the DataModule for verification.
dm_verify = ChestXRayDataModule(data_dir="/tmp/chest-xray-pneumonia")
# Set up the datasets.
dm_verify.setup(stage="fit")
dataloader_train_verify = dm_verify.train_dataloader()
dataloader_validation_verify = dm_verify.val_dataloader()
dm_verify.setup(stage="predict")
dataloader_test_verify = dm_verify.predict_dataloader()
classes = dataloader_train_verify.dataset.classes

print("Number of training samples:", len(dataloader_train_verify.dataset))
print("Number of validation samples:", len(dataloader_validation_verify.dataset))
print("Number of test samples:", len(dataloader_test_verify.dataset))
print("Image size:", tuple(dataloader_train_verify.dataset[0][0].shape))

# %% [markdown]
# ## Visualize the dataset

# %% [markdown]
# To appreciate the challenge our model is undertaking, it's helpful to recognize the general visual patterns associated with each class. Think of a chest X-ray as a picture where dense materials like bone appear white, and air-filled spaces like healthy lungs look dark. An infection can cause parts of the lungs to fill with fluid, making them look hazy or white.
#
# Keep in mind that these are simplified observations for this assignment; a definitive diagnosis requires the skill of a trained medical expert.
#
# - A **Normal** chest X-ray generally shows lungs that are clear and dark, indicating they are properly filled with air. You can typically see the sharp outlines of the heart, diaphragm, and rib cage.
# - **Bacterial Pneumonia** often presents as a dense, white, or cloudy patch that is more localized to a specific area of the lung, sometimes called a "consolidation".
# - In comparison, **Viral Pneumonia** tends to look more widespread and scattered. The pattern is often a more diffuse, hazy, or streaky whiteness that can be seen throughout both lungs.

# %%
indexes = np.random.choice(range(len(dataloader_train_verify.dataset)), size=16, replace=False)
samples = [dataloader_train_verify.dataset[index] for index in indexes]
# ImageNet normalization parameters
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

fig, axs = plt.subplots(4, 4, figsize=(10, 10))
fig.suptitle('Random samples')

for ax, sample in zip(axs.flatten(), samples):
    # Reverse the normalization to get back to [0, 1] range
    unnormalized_image = (sample[0] * std) + mean
    # Clip values to ensure they are strictly within [0, 1]
    unnormalized_image = torch.clamp(unnormalized_image, 0.0, 1.0)
    ax.imshow(unnormalized_image.permute(1, 2, 0))
    ax.set_title(f"{classes[sample[1]]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
labels, sizes = np.unique(dataloader_train_verify.dataset.targets, return_counts=True)

fig, ax = plt.subplots()
ax.pie(sizes, textprops={'color': "w", 'fontsize': '12'}, autopct=lambda pct: "{:.2f}%\n({:d})".format(pct, round(pct/100 * sum(sizes))))
ax.legend([f"{label} ({classes[label]})" for label in labels])
ax.set_title("Class")
plt.show()

# %%
# Use scikit-learn's utility to automatically calculate class weights.
class_weights = compute_class_weight(
    # The strategy for calculating weights. 'balanced' is automatic.
    class_weight='balanced',
    # The array of unique class labels (e.g., [0, 1]).
    classes=labels,
    # The list of all training labels, used to count class frequencies.
    y=dataloader_train_verify.dataset.targets
)

# Convert the NumPy array of weights into a PyTorch tensor of type float
class_weights = torch.tensor(class_weights, dtype=torch.float)


# %% [markdown]
# ## Load the pre-trained model

# %% [markdown]
# We will create a [LightningModule](https://lightning.ai/docs/pytorch/stable/core-api/lightning_module) which is the central command center for our model. It brings together the neural network architecture (our pre-trained [ResNet-18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html)), the loss function for measuring error, the metrics for tracking performance, and the optimizers that drive the learning process. By organizing these components into a single class, we create a clean, portable, and highly structured system.

# %%
class ChestXRayClassifier(L.LightningModule):
    """A LightningModule that is focused on tracking validation loss and accuracy."""
    def __init__(self, model_weights_path, class_weights, num_classes=3, learning_rate=1e-3, weight_decay=1e-2):
        """
        Initializes the ChestXRayClassifier module.

        Args:
            model_weights_path (str): The file path to the pre-trained ResNet-18 model weights.
            num_classes (int): The number of classes for classification. Defaults to 3.
            learning_rate (float): The learning rate for the optimizer. Defaults to 1e-3.
            weight_decay (float): The weight decay (L2 penalty) for the optimizer. Defaults to 1e-2.
        """
        super().__init__()
        # Save all __init__ arguments (model_weights_path, num_classes, etc.) to self.hparams
        # For example, you’ll access `num_classes` as `self.hparams.num_classes`
        self.save_hyperparameters()

        # Initialize a ResNet-18 model without pre-trained weights.
        self.model = resnet18(weights=None)

        # Replace the classifier head to match the number of classes for the new task.
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

        # Load the state dictionary (weights) from the local file.
        self.model.load_state_dict(torch.load(model_weights_path))

        # Freeze all the parameters in the model.
        for param in self.model.parameters():
            param.requires_grad = False

        # Unfreeze ONLY the parameters of the new classifier head.
        for param in self.model.fc.parameters():
            param.requires_grad = True

        # Define the Cross Entropy loss function.
        self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        
        # Define the accuracy metric using `Accuracy`.
        # Remember to specify the task and the number of classes.
        self.accuracy = Accuracy(task="multiclass", num_classes=num_classes)

    def on_train_start(self):
        """Called at the start of training to move loss weights to the correct device."""
        self.loss_fn = nn.CrossEntropyLoss(weight=self.hparams.class_weights.to(self.device))

    def forward(self, x):
        """
        Defines the forward pass of the model.

        Args:
            x (torch.Tensor): The input tensor of images.
        """
        return self.model(x)

    def training_step(self, batch, batch_idx=None):
        """
        Performs a single training step. Loss calculation is required for backpropagation.

        Args:
        batch (tuple): A tuple containing the input images and their labels.
        batch_idx (int): The index of the current batch. The Lightning Trainer
                        requires this argument, but it's not utilized in this
                        implementation as the logic is the same for all batches.
        """
        # Unpack the batch into images and labels.
        x, y = batch
        # Perform a forward pass to get the model's logits.
        logits = self(x)
        # Calculate the loss by comparing the logits to the true labels.
        loss = self.loss_fn(logits, y)
        # Calculate the accuracy.
        acc = self.accuracy(logits, y)
        
        # Log metrics for this validation epoch and show them in the progress bar.
        self.log_dict({'train_loss': loss, 'train_acc': acc}, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx=None):
        """
        Performs a single validation step and logs only the loss and accuracy.

        Args:
        batch (tuple): A tuple containing the input images and their labels.
        batch_idx (int): The index of the current batch. The Lightning Trainer
                        requires this argument, but it's not utilized in this
                        implementation as the logic is the same for all batches.
        """
        # Unpack the batch into images and labels.
        x, y = batch
        # Perform a forward pass to get the model's logits.
        logits = self(x)
        # Calculate the loss.
        loss = self.loss_fn(logits, y)
        # Calculate the accuracy.
        acc = self.accuracy(logits, y)
        
        # Log metrics for this validation epoch and show them in the progress bar.
        self.log_dict({'val_loss': loss, 'val_acc': acc}, on_epoch=True, prog_bar=True)

    def predict_step(self, batch):
        """
        Performs a single prediction step and returns the predicted labels and the true labels.

        Args:
        batch (tuple): A tuple containing the input images and their labels.
        """
        x, y = batch
        
        return self.model(x).argmax(1), y

    def configure_optimizers(self):
        """Configures the optimizers and learning rate scheduler."""
        # Create the optimizer.
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)

        # Create the learning rate scheduler.
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
        
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}


# %% [markdown]
# ## Train the model

# %% [markdown]
# Training a model for too long can lead to [overfitting](https://en.wikipedia.org/wiki/Overfitting), while stopping too soon can result in an undertrained model. A common technique to find the right balance is **early stopping**.
#
# Lightning's [EarlyStopping](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.EarlyStopping.html) callback monitors a specific metric and automatically stops the training process once a desired performance threshold is met. This ensures we train just long enough to achieve your goal without wasting computational resources.

# %%
epochs = 10

# Instantiate the EarlyStopping callback.
early_stop_callback = EarlyStopping(
    # Specify the metric to monitor as validation accuracy.
    monitor="val_acc",
    # Set the value that the monitored metric must reach to stop training.
    stopping_threshold=0.85,
    # Set patience to half of the total epochs.
    patience=int(epochs * 0.5),
    # Set the mode to "max" because a higher accuracy is better.
    mode="max"
)


# %% [markdown]
# We can now configure the training process. The Lightning's [Trainer](https://lightning.ai/docs/pytorch/stable/core-api/trainer) is the engine that orchestrates the entire training loop, handling everything from hardware acceleration to callbacks automatically.

# %%
class MetricsCollector(Callback):
    def __init__(self):
        self.metrics = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    def on_train_epoch_end(self, trainer, pl_module):
        # Retrieve logged metrics for this epoch
        if "train_loss" in trainer.callback_metrics:
            self.metrics["train_loss"].append(trainer.callback_metrics["train_loss"].item())
        if "train_acc" in trainer.callback_metrics:
            self.metrics["train_acc"].append(trainer.callback_metrics["train_acc"].item())
    
    def on_validation_epoch_end(self, trainer, pl_module):
        if "val_loss" in trainer.callback_metrics:
            self.metrics["val_loss"].append(trainer.callback_metrics["val_loss"].item())
        if "val_acc" in trainer.callback_metrics:
            self.metrics["val_acc"].append(trainer.callback_metrics["val_acc"].item())

metrics_collector = MetricsCollector()

# %%
# Instantiate the PyTorch Lightning Trainer with specific configurations.
trainer = L.Trainer(
    # Set the maximum number of training epochs.
    max_epochs=epochs,
    # Automatically select the best hardware accelerator (GPU, CPU).
    accelerator="auto", 
    # Use a single device.
    devices=1, 
    # Enable 16-bit mixed-precision training to speed up computation.
    precision='16-mixed',
    # Add callback
    callbacks=[early_stop_callback, metrics_collector],
    # Disable the default logger.
    logger=False,
    # Show the training progress bar.
    enable_progress_bar=True,
    # Disable the model summary printout
    enable_model_summary=False,
    # Disable automatic model checkpointing.
    enable_checkpointing=False
)

# %% [markdown]
# Training a model for a task like this isn't a quick process; it requires a significant amount of time and computation. To save time, we will load pre-trained weights for the ResNet-18 model backbone.
#
# The model was trained using a two-stage training strategy. The original ResNet-18 model was trained on general images (like photos of cats, dogs, and cars), not medical scans. While its core layers are excellent at detecting basic shapes and textures, they need to be adapted for the specific patterns found in X-rays. This two-stage approach provides a much faster turnaround with limited resources compared to training the entire model from scratch.
#
# - **Feature Extraction**: First, only the new classifier head was trained for **10** epochs with a learning rate of **1e-3**. This quickly teaches the final layer to make predictions based on the general features from the frozen ResNet backbone.
# - **Fine-Tuning**: Simply training the classifier head isn't always enough. In this stage, the last two convolutional blocks (layer3 and layer4) of the ResNet model were "unfrozen" and the entire model was trained for another **15** epochs with a much smaller learning rate of **1e-5**. This carefully adjusts the pre-trained layers to become better at identifying pneumonia-specific patterns.
#
# After this two-stage process, the model achieved a final validation accuracy of approximately **80%**.

# %% language="bash"
#
# if [ -e "/tmp/resnet18_chest_xray_classifier_weights.pth.gz" ]; then
#     echo "resnet18_chest_xray_classifier_weights.pth.gz already exists!"
# else
#     gdown 1UjUOoU1uf9vv5e2-ThN1U6026DYqbMq3 -O /tmp/
# fi
#
# gunzip -kf /tmp/resnet18_chest_xray_classifier_weights.pth.gz

# %%
# Instantiate the DataModule to handle data loading and transformations.
dm = ChestXRayDataModule(data_dir="/tmp/chest-xray-pneumonia")

# Define the file path for the pre-trained model weights.
pretrained_weights = "/tmp/resnet18_chest_xray_classifier_weights.pth"

# Instantiate the LightningModule, passing in the path to the pre-trained weights.
model = ChestXRayClassifier(model_weights_path=pretrained_weights, class_weights=class_weights)

# Run the training process.
trainer.fit(model, datamodule=dm)

# %%
x_range = [i + 1 for i in range(len(metrics_collector.metrics['train_acc']))]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(x_range, metrics_collector.metrics['train_acc'])
ax1.plot(x_range, metrics_collector.metrics['val_acc'][1:])
ax1.set_xlabel("Epochs")
ax1.set_ylabel("Accuracy")
ax1.legend(["Training", "Validation"])

ax2.plot(x_range, metrics_collector.metrics['train_loss'])
ax2.plot(x_range, metrics_collector.metrics['val_loss'][1:])
ax2.set_xlabel("Epochs")
ax2.set_ylabel("Loss")
ax2.legend(["Training", "Validation"])

plt.show()

# %% [markdown]
# ## Evaluate the model

# %% [markdown]
# Our analysis is more complete when you look at how your model performs on individual images. 

# %%
# Put the model in eval mode
model.eval()
dm.setup(stage="predict")
dataloader_test = dm.predict_dataloader()

indexes = np.random.choice(range(len(dataloader_test.dataset)), size=16, replace=False)
samples = [dataloader_test.dataset[index] for index in indexes]
# ImageNet normalization parameters
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

fig, axs = plt.subplots(4, 4, figsize=(15, 15))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0)
        y_pred = model(X).argmax(1).item()
        # Reverse the normalization to get back to [0, 1] range
        unnormalized_image = (sample[0] * std) + mean
        # Clip values to ensure they are strictly within [0, 1]
        unnormalized_image = torch.clamp(unnormalized_image, 0.0, 1.0)
        ax.imshow(unnormalized_image.permute(1, 2, 0))
        ax.set_title(f"True: {classes[sample[1]]} \nPred: {classes[y_pred]}")
        ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# We will generate a confusion matrix. This powerful tool will show not just how many predictions were correct, but also what kind of mistakes the model made (e.g., confusing Bacterial Pneumonia with Viral Pneumonia).

# %%
y_pred, y_test = [torch.cat(y).tolist() for y in zip(*trainer.predict(model, dataloaders=dm))]

print(classification_report(y_test, y_pred, target_names=classes, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=classes, xticks_rotation="vertical")
plt.grid(False)
plt.show()
