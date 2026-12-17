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
# # Request Dispatcher

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-7.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Build an AI Powered Request Dispatcher.

# %% [markdown]
# In the world of AI-powered chat and large language models, delivering a great response begins with understanding the user's prompt. Before any system can act, it must first know what is being asked. Is the user asking a question? Do they want to brainstorm ideas? Or are they requesting a summary?
#
# We're going to build an **AI Powered Request Dispatcher**, the essential first step for any advanced AI system. Our model will learn to analyze and classify the intent behind any user request, ensuring it gets routed to the correct specialized tool for a perfect response. Think of it as the smart front door for a powerful AI application.

# %% [markdown]
# ## Import libraries

# %%
import pandas as pd
import torch
from transformers import AutoTokenizer, DataCollatorWithPadding, AutoModelForSequenceClassification
from torch.utils.data import Dataset, random_split, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import numpy as np
from datetime import datetime
from torch import nn, optim
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# Every great AI system is built on a foundation of high-quality data. For your **AI Powered Request Dispatcher**, that foundation is the [Databricks Dolly 15k](https://www.kaggle.com/datasets/snehilsanyal/databricks-dolly-15k-dataset), an open source, instruction following dataset created by thousands of Databricks employees. It contains over 15,000 high quality prompt and response pairs designed to make language models more helpful and interactive.

# %%
# Load the dataset
data_url = "https://raw.githubusercontent.com/LuisAngelMendozaVelasco/PyTorch_for_Deep_Learning_Professional_Certificate/refs/heads/main/PyTorch-Techniques_and_Ecosystem_Tools/Week3/Labs/Assignment/databricks-dolly-15k-dataset/databricks-dolly_augmented.csv"
df = pd.read_csv(data_url)
df.head()

# %%
df.info()

# %% [markdown]
# ## Preprocess the dataset

# %% [markdown]
# We will clean, refine, and structure our dataset to ensure our dispatcher learns from clear and meaningful signals.
#
# In a real-world project, we often need to make strategic decisions about our target classes. The raw dataset has several granular categories. To create a more focused and effective dispatcher for this assignment, we'll consolidate similar categories. This common practice simplifies the classification task and can lead to a more robust model. We'll merge all question answering types into a single `q_and_a` target and combine `information_extraction` with `summarization` to create a new `information_distillation` category. This simplifies the set of routing targets our dispatcher needs to learn.
#
# With our final categories defined, it's time to translate them into a format the model can understand. We'll convert our text categories into numerical **labels**. We'll also create a reverse mapping dictionary, a tool that will allow us to convert the model's numerical output back into human-readable predictions later on.

# %%
# Remove any rows with missing values to ensure data quality.
df = df.dropna().reset_index(drop=True)

# Create a mapping dictionary to define how categories should be merged.
# Keys are the old category names, and values are the new, consolidated names.
category_map = {
    "general_qa": "q_and_a",
    "open_qa": "q_and_a",
    "closed_qa": "q_and_a",
    "information_extraction": "information_distillation",
    "summarization": "information_distillation"
}

# Use the replace() method on the 'category' column to apply the mapping.
df['category'] = df['category'].replace(category_map)

# Create a dictionary to map each category name to a unique integer ID.
cat2id = {category: i for i, category in enumerate(df['category'].unique())}

# Create the new 'label' column in the DataFrame by applying the mapping.
# The .map() function efficiently converts each category name to its corresponding integer ID.
df['label'] = df['category'].map(cat2id)

# Create the reverse mapping from integer ID back to the category name.
id2cat = {id: category for category, id in cat2id.items()}

# Display a sample of instruction and label pairs.
df = df[["instruction", "label"]]
df.head()


# %% [markdown]
# We will create an efficient, automated data feed for our dispatcher. We'll construct the essential PyTorch components, a custom `Dataset` and powerful `DataLoaders`, that will handle tokenization, batching, and shuffling, ensuring a smooth and efficient training process.
#
# Our `Dataset` will not be just a simple data container, but an intelligent component that will perform on-the-fly tokenization. Every time the training loop will request a sample, our Dataset will grab the raw text, instantly tokenize it with our tokenizer, and pair it with its correct label. This "just-in-time" processing is an efficient and standard practice in modern NLP pipelines.

# %%
class InstructionDataset(Dataset):
    """
    Custom PyTorch Dataset for text classification.

    This Dataset class stores raw texts and their corresponding labels. It is
    designed to work efficiently with a Hugging Face tokenizer, performing
    tokenization on the fly for each sample when it is requested.

    Args:
        texts (list[str]): A list of raw text strings.
        labels (list[int]): A list of integer labels corresponding to the texts.
        tokenizer: A Hugging Face tokenizer instance used for processing text.
    """
    def __init__(self, texts, labels, tokenizer):
        # Store the list of raw text strings
        self.texts = texts
        # Store the list of integer labels
        self.labels = labels
        # Store the tokenizer instance that will process the text
        self.tokenizer = tokenizer

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.texts)

    def __getitem__(self, idx):
        """
        Retrieves and processes one sample from the dataset.

        For a given index, this method fetches the corresponding text and label,
        tokenizes the text, and returns a dictionary of tensors.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            dict: A dictionary containing the tokenized inputs ('input_ids',
            'attention_mask') and the 'labels' as tensors.
        """
        # Get the raw text and label for the specified index
        text = self.texts[idx]
        label = self.labels[idx]
        # Tokenize the text. This single call handles cleaning, tokenization,
        # conversion to numerical IDs, and truncation.
        # Set `truncation` to `True` and `max_length` as 512
        encoding = self.tokenizer(text, truncation=True, max_length=512)
        # Add the label to the encoding dictionary and convert it to a tensor
        # Set `dtype` as `torch.long`
        encoding['labels'] = torch.tensor(label, dtype=torch.long)

        return encoding


# %% [markdown]
# In modern NLP, we rarely build from scratch. Instead, we'll leverage a powerful, pre-trained foundation to give our project a massive head start.
#
# Our choice is [DistilBERT](https://huggingface.co/docs/transformers/en/model_doc/distilbert): a lean, efficient, and powerful version of the original BERT. For a dispatcher that needs to be fast and responsive, DistilBERT is the perfect starting point.
#
# Of course, a model is only as good as its understanding of language. Alongside the model, we'll load its corresponding [tokenizer](https://nlp.stanford.edu/IR-book/html/htmledition/tokenization-1.html). This integral component is responsible for translating our raw text instructions into the numerical format that DistilBERT understands, acting as the bridge between human language and the model's brain.
#
# Our tokenized instructions are all different lengths, in other words each sentence has different number of words. To train our model efficiently, each batch of data must be a uniform tensor. To handle this, we need a component that can dynamically pad the shorter sequences so that every instruction in the batch matches the length of the longest one. This will ensure perfectly shaped, rectangular tensors are always fed to our dispatcher. We need a **data collator**.
#
# Finally, `DataLoaders` are the workhorses that will serve up perfectly collated and shuffled batches to our model, completing the automated bridge between our raw data and our dispatcher's training loop.

# %%
# Download the pre-trained tokenizer associated with the model.
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
# Create the full dataset
dataset = InstructionDataset(df["instruction"].tolist(), df["label"].tolist(), tokenizer)
# Split the full dataset into an 80% training set, 10% validation set and 10% test set.
dataset_train, dataset_test, dataset_validation = random_split(dataset, [0.8, 0.1, 0.1])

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
labels = np.unique(train_labels)

plt.figure()
sns.countplot(x=train_labels, stat="percent", legend=False)
plt.xticks(range(len(labels)), [id2cat[i] for i in labels], rotation=90)
plt.xlabel("Class")
plt.title("Class distribution")
plt.show()

# %% [markdown]
# A common challenge in real-world datasets is **class imbalance**. Some categories naturally have more data than others. If ignored, our model could become biased, favoring the most common instruction types and performing poorly on rarer ones.
#
# To build a fair and reliable dispatcher, we must address this head-on. We'll calculate **class weights**, which will strategically adjust your loss function. This tells the model to pay extra attention to the under-represented categories, ensuring it learns to classify all instruction types with equal skill.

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
# Fine-tuning a language model with millions of parameters is computationally expensive and time-consuming. A more pragmatic and often equally effective approach is partial fine-tuning (also known as [parameter-efficient fine-tuning (PEFT)](https://arxiv.org/pdf/2312.12148)).
#
# The core idea is simple but powerful: we'll **freeze** the vast majority of the model's pre-trained layers, which already have a strong understanding of language, and only train the last few layers and the final classification head. This dramatically reduces the number of trainable parameters, leading to significantly faster training cycles without a major sacrifice in performance. It's a key strategy for developing models quickly and cost-effectively.

# %%
# Load the base pre-trained model and add a new, untrained sequence
# classification head on top with the specified number of labels.
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=len(labels))

# Freeze ALL model parameters first
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the last 4 transformer layers
# Loop backwards from the end of the layer list for the number of layers you want to unfreeze and train.
for i in range(4):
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
        labels = batch["labels"].to(device)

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
        train_accuracy += (logits.argmax(1) == labels).sum().item()
    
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
            labels = batch["labels"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_function(logits, labels)
            validation_loss += loss.item()
            validation_accuracy += (logits.argmax(1) == labels).sum().item()

    validation_loss /= number_batches
    validation_accuracy /= size

    return validation_accuracy, validation_loss


# %%
# Initialize the CrossEntropyLoss function with the calculated `class_weights`.
loss_function = nn.CrossEntropyLoss(weight=class_weights.to(device))
# Initialize the AdamW optimizer with the specified learning rate and weight decay.
optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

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

    y_pred = model(input_ids=input_ids, attention_mask=attention_mask).logits.argmax(1)
    data = {}
    data["text"] = [i.replace("[CLS]", "").replace("[SEP]", "").replace("[PAD]", "").strip() for i in tokenizer.decode(input_ids)]
    data["true_label"] = [id2cat[i.item()] for i in labels]
    data["pred_label"] = [id2cat[i.item()] for i in y_pred]
    
pd.DataFrame(data)

# %% [markdown]
# The first step in our evaluation is to look beyond single-number metrics. To truly understand our dispatcher, we need to see not just if it was right or wrong, but how it was wrong. This is where a confusion matrix comes in. This powerful visualization breaks down the model's predictions for every category, revealing exactly where it's confident and where it's getting confused. Is it consistently mistaking `brainstorming` for `creative_writing`? The confusion matrix will tell all.

# %%
y_test_ = []
y_pred_ = []

with torch.no_grad():
    for batch in dataloader_test:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        y_test = batch["labels"]
        y_test_ += y_test.tolist()
        y_pred = model(input_ids=input_ids, attention_mask=attention_mask).logits.argmax(1)
        y_pred_ += y_pred.tolist()

print(classification_report(y_test_, y_pred_, target_names=[id2cat[i] for i in range(5)], digits=4))

ConfusionMatrixDisplay.from_predictions(y_test_, y_pred_, display_labels=[id2cat[i] for i in range(5)], xticks_rotation="vertical")
plt.grid(False)
plt.show()
