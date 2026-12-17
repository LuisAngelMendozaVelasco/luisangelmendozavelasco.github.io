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
# # Recipe titles classification

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-6.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Fine-tune DistilBERT model to classify recipe titles.

# %% [markdown]
# [Fine-tuning](https://en.wikipedia.org/wiki/Fine-tuning_(deep_learning)) demonstrates how to adapt a general purpose language model for a specialized task. We'll also see how tools from the Hugging Face ecosystem streamline many of the manual data preparation steps, such as tokenization and padding.

# %% [markdown] vscode={"languageId": "plaintext"}
# ## Import libraries

# %%
import kagglehub
from kagglehub import KaggleDatasetAdapter
import numpy as np
from transformers import AutoTokenizer, DataCollatorWithPadding, AutoModelForSequenceClassification
from torch.utils.data import Dataset, random_split, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from datetime import datetime
from torch import nn, optim
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# We will load the large [Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions) dataset to create a specialized subset of recipes. 

# %%
# Load the dataset from kaggle
df = kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS, "shuyangli94/food-com-recipes-and-user-interactions/versions/2", "RAW_recipes.csv")
df.head()

# %%
# Print the info of the DataFrame
df.info()

# %% [markdown]
# ## Preprocess the dataset

# %% [markdown]
# We will create a recipe dataset from the large [Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions), containing titles for recipes that have been clearly classified as either fruit-based or vegetable-based.

# %%
# Define a list of keywords to identify recipes containing fruit.
fruit_keywords = [
    "apple", "banana", "orange", "strawberry", "grape", "mango", "pineapple", 
    "peach", "pear", "cherry", "berry", "lemon", "lime", "melon"
    ]
# Define a list of keywords to identify recipes containing vegetables.
vegetable_keywords = [
    "carrot", "broccoli", "spinach", "potato", "tomato", "onion", "garlic", "pepper", 
    "lettuce", "cucumber", "celery", "mushroom", "corn", "bean", "pea", "cabbage", "asparagus"
    ]

# Define the main categorization function to be applied to each row.
def categorize_recipe(ingredients_str):
    """
    Categorizes a recipe as 'fruit', 'vegetable', or 'other' based on
    a string of its ingredients.

    Args:
        ingredients_str: The string representation of the ingredient list.

    Returns:
        A string indicating the category ('fruit', 'vegetable', 'other').
    """
    # Check for the presence of any fruit keywords.
    has_fruit = any(keyword in ingredients_str for keyword in fruit_keywords)
    # Check for the presence of any vegetable keywords.
    has_veg = any(keyword in ingredients_str for keyword in vegetable_keywords)

    # Assign mutually exclusive categories based on keyword presence.
    if has_fruit and not has_veg:
        return "fruit"
    if has_veg and not has_fruit:
        return "vegetable"

    # Return 'other' for recipes with both, or no, keywords.
    return "other"

# Apply the categorization function to each recipe's ingredients.
df["category"] = df["ingredients"].apply(categorize_recipe)
# Filter the DataFrame to keep only 'fruit' and 'vegetable' categories.
df = df[df["category"].isin(["fruit", "vegetable"])]
# Create the numerical 'label' column: 0 for 'fruit', 1 for 'vegetable'
df["label"] = df["category"].map(lambda x: 0 if x == "fruit" else 1)
# Drop rows with missing values in the 'name'
df = df.dropna(subset=['name'])
# Create the final subset DataFrame with only the selected columns.
df = df[["name", "label"]]
df.head()

# %%
df.info()


# %% [markdown]
# The next step is to define a PyTorch Dataset to wrap our data and then use DataLoaders to create iterable batches.
#
# We will start by defining a `RecipeDataset` class, the purpose of which is to use a [Hugging Face](https://en.wikipedia.org/wiki/Hugging_Face) tokenizer to convert a single raw text sample into the required numerical tensors on the fly, right when the model needs it.
#
# Define the `RecipeDataset` which will serve as a container for our data and manage the on the fly [tokenization process](https://nlp.stanford.edu/IR-book/html/htmledition/tokenization-1.html).
#
# - **\_\_init__**: Initializes the dataset by storing our texts, labels, and the tokenizer.
# - **\_\_len__**: Returns the total number of samples in our dataset.
# - **\_\_getitem__**: This is the core method where the on the fly processing occurs. For each text sample, the single call to the tokenizer performs all the complex preprocessing steps you previously handled manually. It cleans the text, tokenizes it into sub words, converts tokens to numerical IDs using its built in vocabulary, and creates an attention mask. The method then combines these tensors with the correct label into a dictionary, ready for the model.

# %%
class RecipeDataset(Dataset):
    """
    Custom PyTorch Dataset for text classification.

    This Dataset class stores raw texts and their corresponding labels. It is
    designed to work efficiently with a Hugging Face tokenizer, performing
    tokenization on the fly for each sample when it is requested.
    """
    def __init__(self, texts, labels, tokenizer):
        """
        Initializes the RecipeDataset.

        Args:
            texts: A list of raw text strings.
            labels: A list of integer labels corresponding to the texts.
            tokenizer: A Hugging Face tokenizer instance for processing text.
        """
        # Store the list of raw text strings.
        self.texts = texts
        # Store the list of integer labels.
        self.labels = labels
        # Store the tokenizer instance that will process the text.
        self.tokenizer = tokenizer

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        # Return the size of the dataset based on the number of texts.
        return len(self.texts)

    def __getitem__(self, idx):
        """
        Retrieves and processes one sample from the dataset.

        For a given index, this method fetches the corresponding text and label,
        tokenizes the text, and returns a dictionary of tensors.

        Args:
            idx: The index of the sample to retrieve.

        Returns:
            A dictionary containing the tokenized inputs ('input_ids',
            'attention_mask') and the 'labels' as tensors.
        """
        # Get the raw text and label for the specified index.
        text = self.texts[idx]
        label = self.labels[idx]
        # Tokenize the text, handling tasks like cleaning, numerical conversion,
        # and truncation. Padding is handled later by a DataCollator.
        encoding = self.tokenizer(text, truncation=True, max_length=512)
        # Add the label to the encoding dictionary and convert it to a tensor.
        encoding['labels'] = torch.tensor(label, dtype=torch.long)

        # Return the dictionary containing all processed data for the sample.
        return encoding


# %% [markdown]
# Specifically, we will be using the [DistilBERT](https://huggingface.co/distilbert-base-uncased) model. This involves loading another key component that is designed to work together:
#
# - **The Tokenizer**: This is the bridge between our raw text and the model. It will translate our recipe titles into the specific numerical format the model was trained on. Each pre-trained model has its own specific tokenizer, and it is crucial to use the one that matches our model.

# %%
# Download the pre-trained tokenizer associated with the model.
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
# Create the full dataset
dataset = RecipeDataset(df["name"].tolist(), df["label"].tolist(), tokenizer)
# Split the full dataset into an 80% training set, 10% validation set and 10% test set.
dataset_train, dataset_test, dataset_validation = random_split(dataset, [0.8, 0.1, 0.1])
classes = ["fruit", "vegetable"]

# Data collator handles dynamic padding for each batch
data_collator = DataCollatorWithPadding(tokenizer)
# Create the DataLoader for the training set with `data_collator`
dataloader_train = DataLoader(dataset_train, batch_size=32, shuffle=True, collate_fn=data_collator)
# Create the DataLoader for the test set with `data_collator`
dataloader_test = DataLoader(dataset_test, batch_size=32, collate_fn=data_collator)
# Create the DataLoader for the validation set with `data_collator`
dataloader_validation = DataLoader(dataset_validation, batch_size=32, collate_fn=data_collator)

print("Number of training samples:", len(dataset_train))
print("Number of validation samples:", len(dataset_validation))
print("Number of test samples:", len(dataset_test))

# %% [markdown]
# ## Visualize the class distribution

# %%
# Extract all labels from the training set to calculate class weights for handling imbalance.
train_labels = [dataset_train.dataset.labels[i] for i in dataset_train.indices]
labels, sizes = np.unique(train_labels, return_counts=True)

fig, ax = plt.subplots()
ax.pie(sizes, textprops={'color': "w", 'fontsize': '12'}, autopct=lambda pct: "{:.2f}%\n({:d})".format(pct, round(pct/100 * sum(sizes))))
ax.legend([f"{label} ({classes[label]})" for label in labels])
ax.set_title("Class")
plt.show()

# %% [markdown]
# We will have to calculate class weights to address the data imbalance in our training set.

# %%
# Use scikit-learn's utility to automatically calculate class weights.
class_weights = compute_class_weight(
    # The strategy for calculating weights. 'balanced' is automatic.
    class_weight='balanced',
    # The array of unique class labels (e.g., [0, 1]).
    classes=labels,
    # The list of all training labels, used to count class frequencies.
    y=train_labels
)

# Convert the NumPy array of weights into a PyTorch tensor of type float
class_weights = torch.tensor(class_weights, dtype=torch.float)

# %% [markdown]
# ## Load the pretrained model

# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")

# %% [markdown]
# We will be using the [DistilBERT](https://huggingface.co/distilbert-base-uncased) model. This is a powerful neural network that has already learned to understand language from a massive amount of text. Its role is to provide a strong foundation of language understanding that we will adapt for our recipe classification task.
#
# While **fine-tuning** the entire model is effective, it can be computationally expensive. Now, we will explore a more efficient strategy known as **partial fine-tuning**. Instead of training the entire model, we will strategically freeze the majority of the model's layers and train only those most effective for adapting to the new task.
#
# The decision of which layers to freeze is based on how [transformers](https://en.wikipedia.org/wiki/Transformer_(deep_learning)) learn hierarchically:
#
# - **Earlier Layers**: The layers closer to the input learn general language features, such as grammar and basic word relationships. Since these features are useful for almost any task, they are often kept frozen. In our DistilBERT model, these are the `embeddings` and the first four `TransformerBlock` layers.
#
# - **Later Layers**: The layers closer to the output learn more complex and abstract features that become more specialized to the data they are trained on. These are the layers we typically want to unfreeze to adapt the model to the nuances of our new task. In our model, these are the last two `TransformerBlock` layers and the final classification layers.
#
# For the task at hand, we will unfreeze and train the final classifier head and the last two transformer layers (later layers). This allows the model to adjust its high level feature extraction to the nuances of recipe classification, while still leveraging the robust, general language understanding from its frozen layers.
#
# 1. Our first step is to freeze all parameters in the model by setting their `requires_grad` attribute to `False`. This prevents their weights from being updated during the training process.
# 2. Next, we will unfreeze the last two transformer layers to make them trainable by setting their `requires_grad` attribute back to `True`.
# 3. The final step is to unfreeze the model's classification head, which consists of the `pre_classifier` and `classifier` layers, to ensure it can be trained on our new task.

# %%
# Load the base pre-trained model and add a new, untrained sequence
# classification head on top with the specified number of labels.
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=1)

# Freeze ALL model parameters first
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the last 2 transformer layers
# Loop backwards from the end of the layer list for the number of layers you want to unfreeze and train.
for i in range(2):
    # Access the list of all transformer layers in the DistilBERT 
    # Select a layer using negative indexing (e.g., -1 for the last, -2 for the second to last).
    layer_to_unfreeze = model.distilbert.transformer.layer[-(i + 1)]
    
    # Iterate through all parameters of the selected layer.
    for param in layer_to_unfreeze.parameters():
        # Set requires_grad to True to make the parameter trainable.
        param.requires_grad = True

# Unfreeze the classifier head
# The final layers of the model must be made trainable to adapt to the new task.
# For DistilBERT, this head consists of two linear layers.
# Unfreeze the pre_classifier layer.
for param in model.pre_classifier.parameters():
    param.requires_grad = True

# Unfreeze the final classifier layer.
for param in model.classifier.parameters():
    param.requires_grad = True

model = model.to(device)
print("\nDistilBERT model architecture after partial fine-tuning:\n")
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

    for batch in dataloader:
        # Unpack the batch and move all tensors to the active device.
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].float().unsqueeze(1).to(device)

        # Clear any gradients from the previous iteration
        optimizer.zero_grad()

        # Perform a forward pass to get the model's raw outputs (logits).
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

        # Calculate the loss for the current batch
        loss = loss_function(logits, labels)

        # Perform backpropagation to compute gradients
        loss.backward()

        # Update the model's weights based on the computed gradients
        optimizer.step()

        # Accumulate the loss for tracking and reporting
        train_loss += loss.item()

        # Calculate accuracy metrics for the current batch
        y_pred = torch.sigmoid(logits).round()
        train_accuracy += (y_pred == labels).sum().item()
    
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
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].float().unsqueeze(1).to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_function(logits, labels)
            validation_loss += loss.item()
            y_pred = torch.sigmoid(logits).round()
            validation_accuracy += (y_pred == labels).sum().item()

    validation_loss /= number_batches
    validation_accuracy /= size

    return validation_accuracy, validation_loss


# %%
# Initialize the BCEWithLogitsLoss function with the calculated `class_weights`.
loss_function = nn.BCEWithLogitsLoss(pos_weight=class_weights[1].to(device))
# Initialize the AdamW optimizer with a default learning rate.
optimizer = optim.AdamW(model.parameters(), lr=5e-5)

epochs = 5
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

batch = next(iter(dataloader_test))

with torch.no_grad():
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"]

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    y_pred = torch.sigmoid(logits).round().to(int)
    data = {}
    data["text"] = [i.replace("[CLS]", "").replace("[SEP]", "").replace("[PAD]", "").strip() for i in tokenizer.decode(input_ids)]
    data["true_label"] = [classes[i] for i in labels]
    data["pred_label"] = [classes[i] for i in y_pred]
    
pd.DataFrame(data)

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for batch in dataloader_test:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        y_test = batch["labels"]
        
        y_test_ += y_test.tolist()
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        y_pred = torch.sigmoid(logits).round().to(int)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, target_names=classes, digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=classes)
plt.grid(False)
plt.show()
