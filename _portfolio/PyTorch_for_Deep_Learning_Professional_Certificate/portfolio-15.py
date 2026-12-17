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
# # Model optimization

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-15.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Optimize a Pytorch model using quantization to run efficiently on CPU-only hardware.

# %% [markdown]
# A city wants to deploy AI-powered cameras on their existing fleet of 500 street cleaning vehicles to automatically identify areas that need attention. The city has provided us with a pre-trained **ResNet-18** model that accurately classifies street scenes into three categories: *clean, litter, and recycle*. It works perfectly in the cloud, but there's a catch.
#
# The street cleaning vehicles are equipped with edge devices (similar to Raspberry Pi) with:
#
#     ❌ No GPU
#     ❌ Limited RAM
#     ❌ Constrained storage
#     ❌ CPU-only inference capabilities
#
# The goal is to optimize the model for deployment on these edge devices. The model must:
#
#     ✅ Run efficiently on CPU-only hardware
#     ✅ Fit within the storage constraints
#     ✅ Maintain accuracy above 95%
#     ✅ Achieve inference time under 50ms per image on CPU
#
# For this task we will implement [Quantization-Aware Training (QAT)](https://pytorch.org/blog/quantization-aware-training/), which is a technique that integrates weight precision reduction directly into the pretraining or fine-tuning process of neural networks, significantly outperforming post-training quantization (PTQ) in accuracy retention. ⁠ By inserting "fake quantization" operations into the computation graph, QAT simulates low-precision arithmetic (e.g., 8-bit or 4-bit) during the forward pass while maintaining full-precision gradients via straight-through estimators.

# %% [markdown]
# ## Import libraries

# %%
import kagglehub
import splitfolders
import os
import copy
from torchvision import transforms
from torch.nn.utils import prune
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torch.ao.quantization import QuantStub, DeQuantStub
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from torch import nn
from datetime import datetime
import torch
from torchinfo import summary
import time
import shutil
import random
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# We will use the [CleanStreetDataset](https://www.kaggle.com/datasets/nw8vqlafd/street-classification-dataset), preprocess it, and apply augmentation transforms to prepare the data for training and evaluation.

# %%
output_dir = "/tmp/street-classification-dataset"

if not os.path.exists(output_dir):
    kagglehub.dataset_download("nw8vqlafd/street-classification-dataset", output_dir=output_dir)

    for subdirectory in os.listdir(output_dir):
        if subdirectory not in ['recycle', 'litter', 'clean']:
            shutil.rmtree(f"{output_dir}/{subdirectory}")

dataset_path = "/tmp/street-classification-dataset-splitted"

if not os.path.exists(dataset_path):
    splitfolders.ratio(output_dir, output=dataset_path)

# %%
image_size = (224, 224)
# ImageNet normalization parameters
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
mean_tensor = torch.tensor(mean).view(3, 1, 1)
std_tensor = torch.tensor(std).view(3, 1, 1)
# Lambda function to unnormalize an image
unnormalize_image = lambda image: torch.clamp((image * std_tensor) + mean_tensor, 0, 1)

# Define transforms
train_transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

test_transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

# Create datasets
train_dataset = ImageFolder(root=os.path.join(dataset_path, 'train'), transform=train_transform)
validation_dataset = ImageFolder(root=os.path.join(dataset_path, 'val'), transform=test_transform)
test_dataset = ImageFolder(root=os.path.join(dataset_path, 'test'), transform=test_transform)

# Create dataloaders
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
validation_loader = DataLoader(validation_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

classes = train_dataset.classes
print("Number of training samples:", len(train_dataset))
print("Number of validation samples:", len(validation_dataset))
print("Number of test samples:", len(test_dataset))
print("Image shape:", tuple(train_dataset[0][0].shape))

# %% [markdown]
# ## Visualize the dataset

# %%
indexes = random.sample(range(len(train_dataset)), k=16)
samples = [train_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle('Random samples')

for ax, sample in zip(axs.flatten(), samples):
    image = unnormalize_image(sample[0])
    ax.imshow(image.permute(1, 2, 0))
    ax.set_title(f"{classes[sample[1]]}")
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Visualize the class distribution

# %%
plt.figure()
sns.countplot(x=train_dataset.targets, stat="percent", legend=False)
plt.xticks(range(len(classes)), classes)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()


# %% [markdown]
# ## Build the base model

# %% [markdown]
# The **StreetClassifier model** builds on **ResNet-18**, a well-known convolutional neural network pretrained on ImageNet. In this implementation the final classifier layer was replaced so the model can predict the three target classes of our dataset (clean, litter, and recycle).

# %%
class QATBasicBlock(nn.Module):
    """
    ResNet BasicBlock variant where fusible parts are inside nn.Sequential,
    and residual add uses FloatFunctional (quantization-friendly).
    Pattern inside self.block: Conv-BN-ReLU, Conv-BN  -> your fuse pass will fuse these.
    """
    expansion = 1

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        # Main path as a single Sequential so your fuse pass can see adjacent ops
        self.block = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(planes),
        )

        # Downsample path as Sequential (or Identity) so it can be fused too
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        else:
            self.downsample = nn.Identity()

        # FloatFunctional add so the residual add is quantization-aware
        self.skip_add = torch.nn.quantized.FloatFunctional()
        self.out_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        if not isinstance(self.downsample, nn.Identity):
            identity = self.downsample(x)

        out = self.block(x)
        out = self.skip_add.add(out, identity)  # quantization-friendly residual add
        out = self.out_relu(out)
        
        return out


# %%
class QATResNet18(nn.Module):
    """
    A ResNet18 layout rearranged for your fuse_model_inplace (fuses only inside nn.Sequential).
    Includes QuantStub/DeQuantStub so QAT prepare/convert works cleanly.
    """
    def __init__(self, num_classes=1000):
        super().__init__()

        self.quant = nn.Identity()

        # Stem as Sequential so Conv-BN-ReLU can fuse
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 4 stages: [2,2,2,2] blocks, strides: [1,2,2,2]
        self.layer1 = self._make_layer(64,  64,  blocks=2, stride=1)
        self.layer2 = self._make_layer(64,  128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * QATBasicBlock.expansion, num_classes)

        self.dequant = nn.Identity()

    def _make_layer(self, inplanes, planes, blocks, stride):
        layers = [QATBasicBlock(inplanes, planes, stride=stride)]

        for _ in range(1, blocks):
            layers.append(QATBasicBlock(planes, planes, stride=1))
        
        # Put the stack into a Sequential so your fuse pass recurses into it
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.quant(x)

        x = self.stem(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        x = self.dequant(x)
        
        return x


# %% [markdown]
# We will work with a **pretrained StreetClassifier model**.

# %% language="bash"
#
# if [ -e "/tmp/street_classifier_weights.pt.gz" ]; then
#     echo "street_classifier_weights.pt.gz already exists!"
# else
#     gdown 1jggza1JwdhU_MtfNvKp2GPEwea_A7JQW -O /tmp/
# fi
#
# gunzip -kf /tmp/street_classifier_weights.pt.gz

# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

model = QATResNet18(num_classes=3)
# Load the final model checkpoint
weights = torch.load("/tmp/street_classifier_weights.pt")
model.load_state_dict(weights)
model = model.to(device)

summary(model, input_size=next(iter(train_loader))[0].shape)

# %% [markdown]
# ## Evaluate the base model

# %%
# Put the model in eval mode
model.eval()

indexes = random.sample(range(len(test_dataset)), k=16)
samples = [test_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(10, 10))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0).to(device)
        y_pred = model(X)
        image = unnormalize_image(sample[0])
        ax.imshow(image.permute(1, 2, 0))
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
    for X_test, y_test in test_loader:
        X_test = X_test.to(device)
        y_test_ += y_test.tolist()
        y_pred = model(X_test).argmax(1)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, target_names=classes, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=classes)
plt.grid(False)
plt.show()


# %% [markdown]
# ## Quantization-Aware Training (QAT)

# %% [markdown]
# We'll make the model **quantization-friendly** and prepare it for **INT8 training** by:
#
# 1. Fusing ops that commonly appear together (e.g., `Conv + BN + ReLU`) into single fused modules.
# 2. Preparing for QAT, which inserts observers and fake-quantization modules so the model "feels" INT8 during training and learns robust, quantization-tolerant weights.
#
# **Quantization-Aware Training (QAT)** simulates INT8 behavior during training (via fake-quant) so that, after conversion, the final INT8 model preserves more accuracy than [post-training quantization (PTQ)](https://docs.pytorch.org/TensorRT/ts/ptq.html) alone, especially on CNNs.
#
# Benefits:
#
# - Higher accuracy under INT8 vs. dynamic/static PTQ on many convolutional models.
# - Production-ready path: train with fake-quant → convert to real INT8 → deploy.
# - Works with standard PyTorch tooling (eager mode, observers, qconfigs).

# %%
def fuse_model_inplace(model: nn.Module) -> nn.Module:
    """
    Recursively apply best-effort eager fusion to:
        Conv+BN+ReLU, Conv+BN, Conv+ReLU, Linear+ReLU
    Only fuses *adjacent* modules inside nn.Sequential blocks.
    Modifies `model` in-place and returns the *same instance*.
    """
    for _, child in model.named_children(): # Iterate over the named children of the model
        # Recurse first
        fuse_model_inplace(child) # Recursively apply best-effort eager fusion to the child

        # Then scan this child if it's a Sequential
        if isinstance(child, nn.Sequential) and len(child) >= 2: # Check if the child is a Sequential and has at least 2 layers
            # BN folding prefers eval; don't mutate outer state permanently
            was_training = child.training # Get the training state of the child
            child.eval() # Set the child to eval mode
            i = 0

            while i < len(child) - 1: # Iterate over the child layers - 1
                a, b = child[i], child[i + 1] # Get the two adjacent layers at i and i + 1
                
                if i + 2 < len(child): # Check if the third layer (i+2 > len(child))exists
                    c = child[i + 2] # Get the third layer
                else:
                    c = None # set the third layer to None

                # Conv + BN + ReLU
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d) and isinstance(c, nn.ReLU): # Check if the first layer is a Conv2d, the second layer is a BatchNorm2d, and the third layer is a ReLU
                    torch.quantization.fuse_modules(child, [str(i), str(i+1), str(i+2)], inplace=True) # Try to fuse the three layers
                    i += 3 
                    continue 
                # Conv + BN
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d): # Check if the first layer is a Conv2d and the second layer is a BatchNorm2d
                    torch.quantization.fuse_modules(child, [str(i), str(i+1)], inplace=True) # Try to fuse the two layers
                    i += 2 
                    continue 
                # Conv + ReLU
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.ReLU): # Check if the first layer is a Conv2d and the second layer is a ReLU
                    torch.quantization.fuse_modules(child, [str(i), str(i+1)], inplace=True) # Try to fuse the two layers
                    i += 2 
                    continue 
                # Linear + ReLU
                if isinstance(a, nn.Linear) and isinstance(b, nn.ReLU): # Check if the first layer is a Linear and the second layer is a ReLU
                    torch.quantization.fuse_modules(child, [str(i), str(i+1)], inplace=True) # Try to fuse the two layers
                    i += 2 
                    continue 

                i += 1 

            if was_training: # Check if the child was training
                child.train() # Set the child to train mode

    return model # Return the model


# %% [markdown]
# The following function wraps our FP32 model with QuantStub/DeQuantStub. During QAT/inference prep:
#
# - Inputs are quantized → model body runs with fake-quant/observers → outputs dequantized.
# - This scaffolding allows eager-mode QAT to be applied cleanly.

# %%
# Wrapper for QAT
class QATWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.quant = QuantStub()
        self.m = m
        self.dequant = DeQuantStub()
    
    def forward(self, x):
        x = self.quant(x)
        x = self.m(x)
        x = self.dequant(x)
        
        return x


# %% [markdown]
# The following function returns a QAT-ready copy of an FP32 model by selecting an appropriate quantized backend, fusing eligible blocks (e.g., `Conv+BN(+ReLU)`), attaching a default QAT qconfig, and running eager-mode to insert observers and fake-quant modules.
#
# The function has the following stages:
#
# 1. **Clone & Switch to Train Mode (No Mutation)**
#     - Create a deep copy of the input model so the original remains intact.
#     - Put the copy in training mode: .train() (QAT requires training mode).
#
# 2. **Select Quantized Backend**
#     - Set torch.backends.quantized.engine to the requested backend if available.
#     - Defaults: "fbgemm" (x86) or "qnnpack" (ARM).
#     - If unsupported, keep the runtime's current engine (best-effort).
#
# 3. **Fuse Eligible Modules (Best-Effort)**
#     - Call the created helper fuse_model_inplace(qat) to fuse common patterns like (Conv, BN, ReLU), (Conv, BN), (Conv, ReLU), (Linear, ReLU).
#
# 4. **Insert Observers & Fake-Quant (Eager QAT Prepare)**
#     - Call aoq.prepare_qat(qat, inplace=True) to add observers and fake-quant modules throughout the network.
#     - These modules simulate quantization effects during training.
#     - Ensure the returned module is in train() mode and ready for QAT fine-tuning.
#
# Return the new (deep-copied) QAT-ready model.
#
# The output of this function will then be fine-tuned for a few epochs. During training, the inserted observers and fake-quantization modules learn appropriate scales/zero-points, enabling a high-accuracy post-training convert to INT8 later.

# %%
def prepare_qat(model, backend="fbgemm"):
    """
    Return a **QAT-ready copy** of `model`:
        - Sets quantized backend (default: 'fbgemm')
        - Applies best-effort fusion (Conv+BN(+Act))
        - Attaches a default QAT qconfig
        - Runs eager-mode prepare_qat to insert observers/fake-quant
        - Returns the prepared module in **train()** mode

    The original `model` **must not** be mutated.

    Parameters
    ----------
    model : nn.Module
        FP32 model to prepare for QAT.
    backend : str
        Quantized engine (use 'fbgemm' on x86; 'qnnpack' on ARM).

    Returns
    -------
    nn.Module
        A new, QAT-ready model (with observers) in training mode.
    """
    # 1) Work on a copy; do not mutate the original
    qat = copy.deepcopy(model) # Create a deep copy of the model and set it to train mode
    qat.eval()

    # 2) Fuse eligible modules (best-effort; safe no-op if unsupported)
    fuse_model_inplace(qat) # Fuse the eligible modules (qat)

    # 3) Attach default QAT qconfig
    qat.qconfig = torch.quantization.get_default_qat_qconfig(backend)

    # 4) Prepare for QAT (insert observers/fake-quant)
    qat.train()
    torch.quantization.prepare_qat( # Prepare the model for QAT
        qat, # The model to prepare for QAT
        inplace=True, # Set the correct value for inplace
        ) 

    return qat


# %% [markdown]
# ## Train the QAT model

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
# Use the base model to start fresh
model = QATResNet18(num_classes=3)
# Load the final model checkpoint
weights = torch.load("/tmp/street_classifier_weights.pt")
model.load_state_dict(weights)

# Wrap the base model in QATWrapper to add stubs for quantization
wrapped_model = QATWrapper(model)
# Prepare the QAT model
qat_model = prepare_qat(wrapped_model)
qat_model = qat_model.to(device)

summary(qat_model, input_size=next(iter(train_loader))[0].shape)

# %%
# Fine-tune with fake-quant in the loop (can be on GPU)
loss_function = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD((p for p in qat_model.parameters() if p.requires_grad), lr=1e-4, momentum=0.9, weight_decay=1e-4)
epochs = 1

for epoch in range(epochs):
    start_time = datetime.now()
    accuracy, loss = train(qat_model, loss_function, optimizer, train_loader, device)
    val_accuracy, val_loss = validation(qat_model, loss_function, validation_loader, device)
    stop_time = datetime.now()

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - accuracy: {accuracy:.4f} - loss: {loss:.4f} - val_accuracy: {val_accuracy:.4f} - val_loss: {val_loss:.4f}")

# %%
# Convert to real INT8 (runs on CPU)
qat_model.to("cpu")
int8_model = torch.quantization.convert(qat_model)

# %% [markdown]
# ## Evaluate the QAT INT8 model

# %%
# Put the model in eval mode
int8_model.eval()

indexes = random.sample(range(len(test_dataset)), k=16)
samples = [test_dataset[index] for index in indexes]

fig, axs = plt.subplots(4, 4, figsize=(10, 10))
fig.suptitle('Random samples')

with torch.no_grad():
    for ax, sample in zip(axs.flatten(), samples):
        X = torch.unsqueeze(sample[0], 0).to("cpu")
        y_pred = int8_model(X)
        image = unnormalize_image(sample[0])
        ax.imshow(image.permute(1, 2, 0))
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
    for X_test, y_test in test_loader:
        X_test = X_test.to("cpu")
        y_test_ += y_test.tolist()
        y_pred = int8_model(X_test).argmax(1)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, target_names=classes, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=classes)
plt.grid(False)
plt.show()


# %% [markdown]
# ## Compare the base model with the QAT INT8 model

# %%
def bench(m, iters=20, shape = (16, 3, 224, 224), device="cpu"):
    """Helper function to measure inference time of a model on a given device."""
    torch.manual_seed(17)
    m.eval()
    x = torch.randn(shape).to(device)
    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(iters):
            _ = m(x)
    
    return (time.perf_counter() - start) / iters


# %% [markdown]
# Our results:
#
#     ✅ Model Size reduced (75% reduction)
#     ✅ CPU Inference Speed improved by 43%
#     ✅ Accuracy maintained above 95%
#     ✅ Model now runs efficiently on CPU-only edge devices

# %%
# Measure inference time for both models on cpu
model.to("cpu")
int8_model.to("cpu")
base_time = bench(model, device="cpu", shape=(32, 3, 224, 224))
int8_time = bench(int8_model, device="cpu", shape=(32, 3, 224, 224))

# Calculate percentage improvement
time_improvement = ((base_time - int8_time) / base_time) * 100

print(f"Inference time comparison:")
print(f"Base model: {base_time:.4f} seconds per batch")
print(f"qat model: {int8_time:.4f} seconds per batch") 
print(f"Speed improvement: {time_improvement:.1f}%")

# Save both models weights to compare sizes
torch.save(model.state_dict(), "/tmp/base_model_weights.pt")
torch.save(int8_model.state_dict(), "/tmp/int8_model_weights.pt")

# Get file sizes in MB
base_size = os.path.getsize("/tmp/base_model_weights.pt") / (1024 * 1024)
int8_size = os.path.getsize("/tmp/int8_model_weights.pt") / (1024 * 1024)

print(f"\nModel size comparison:")
print(f"Base model: {base_size:.2f} MB")
print(f"qat model: {int8_size:.2f} MB")
print(f"Size reduction: {((base_size - int8_size) / base_size * 100):.1f}%")
