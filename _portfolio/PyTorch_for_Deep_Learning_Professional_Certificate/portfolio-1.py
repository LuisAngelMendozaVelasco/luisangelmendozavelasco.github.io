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
# # Delivery time prediction

# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/LuisAngelMendozaVelasco/luisangelmendozavelasco.github.io/blob/master/_portfolio/PyTorch_for_Deep_Learning_Professional_Certificate/portfolio-1.ipynb"><img src="https://www.tensorflow.org/images/colab_logo_32px.png">Run in Google Colab</a>

# %% [markdown]
# **Objective**: Predict the delivery time of a package based on multiple input features using a neural network.

# %% [markdown]
# ## Import libraries

# %% language="bash"
#
# mkdir -p /tmp/portfolio-1
# wget -nc https://raw.githubusercontent.com/LuisAngelMendozaVelasco/PyTorch_for_Deep_Learning_Professional_Certificate/refs/heads/main/PyTorch-Fundamentals/Week1/Labs/Assignment/helper_utils.py -P /tmp/portfolio-1

# %%
import sys
sys.path.append('/tmp/portfolio-1')
import pandas as pd
import helper_utils
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn, optim
from sklearn.model_selection import train_test_split
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# %% [markdown]
# ## Load the dataset

# %% [markdown]
# Here's a breakdown of the data we'll be working with:
#
# - **distance_miles**: The total distance of the delivery route in miles, represented as a floating point number.
#
# - **time_of_day_hours**: The time the order was dispatched for delivery in hours on a 24-hour clock, represented as a floating point number (e.g., 16.07 represents a dispatch time shortly after 4:00 PM).
#
# - **is_weekend**: A binary feature representing the day of the week, where 1 indicates a weekend and 0 indicates a weekday.
#
# - **delivery_time_minutes**: This is our target variable. It's the total time the delivery took in minutes, represented as a floating point number.
#
# To make the scenario more realistic, this data operates under a few business rules: deliveries only occur between 8:00 AM (8.0) and 8:00 PM (20.0), and the company does not deliver further than 20 miles.

# %%
file_url = 'https://raw.githubusercontent.com/LuisAngelMendozaVelasco/PyTorch_for_Deep_Learning_Professional_Certificate/refs/heads/main/PyTorch-Fundamentals/Week1/Labs/Assignment/data/data_with_features.csv'
# Load the dataset from the CSV file
data_df = pd.read_csv(file_url)
data_df.head()

# %%
# Print the info of the DataFrame
data_df.info()

# %% [markdown]
# ## Visualize the dataset

# %% [markdown]
# Visualize the relationships between our features and what we are trying to predict.
#
# We will create a detailed scatter plot that visualizes all four features at once:
# - The **x-axis** will represent the **distance** of the delivery.
# - The **y-axis** will represent the **delivery time**.
# - The **color** of each point will show the **time of day**, with lighter colors for earlier dispatches and darker reds for later ones.
# - The **style** of each point will indicate the **day type**, with solid circles for weekdays and hollow circles for weekends.

# %%
helper_utils.plot_delivery_data(data_df)

# %% [markdown]
# ## Preprocess the dataset

# %% [markdown]
# The visualization above reveals an interesting pattern: some deliveries take longer even for the same distance, likely due to peak traffic during **rush hours**.
#
# Instead of hoping the model learns this complex pattern on its own, we can use [**feature engineering**](https://en.wikipedia.org/wiki/Feature_engineering). This is a creative step where we apply domain knowledge to make these patterns explicit. We will engineer a new feature that directly tells the model when a delivery falls within a rush hour window.
#
# This new feature will be `1` if a delivery was dispatched during the morning rush `(8:00 - 10:00 AM)` or the evening rush `(4:00 - 7:00 PM)` on a weekday, and `0` otherwise.
#
# We will also normalize the *distance_miles* and *time_of_day_hours* columns so they are on a comparable scale, and handle all the necessary tensor operations to structure the data correctly.

# %%
scaler = StandardScaler()
dataset = data_df.copy()

# rush_hour_feature
dataset["is_rush_hour"] = (
    (data_df["is_weekend"] == 0) & \
    (((data_df["time_of_day_hours"] >= 8) & (data_df["time_of_day_hours"] < 10)) | ((data_df["time_of_day_hours"] >= 16) & (data_df["time_of_day_hours"] < 19)))\
        ).map(lambda x: int(x))

# Normalize the distance_miles and time_of_day_hours columns
dataset["distance_miles"] = scaler.fit_transform(data_df["distance_miles"].to_numpy().reshape(-1, 1))
dataset["time_of_day_hours"] = scaler.fit_transform(data_df["time_of_day_hours"].to_numpy().reshape(-1, 1))

dataset.head()

# %% [markdown]
# Finally, we create the features tensor `X` and the targets tensor `y`. 
#
# - **"features" tensor**: This contains the four columns of input data (distance, time of day, weekend flag, rush hour flag) the model will learn from. Notice how the first two columns have been normalized, and the fourth column is our newly engineered `is_rush_hour` feature.
#
# - **"targets" tensor**: This contains only the final `delivery_time_minutes`, separated from the input features. This is the value our model will learn to predict.

# %%
X = dataset.drop(columns=["delivery_time_minutes"]).values
y = dataset["delivery_time_minutes"].values.reshape(-1, 1)

X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# %% [markdown]
# We can visualize the results to confirm our feature engineering worked as expected. The scatter plot shows the relationship between Delivery Time and Distance. The points will be colored based on our new feature, making it easy to distinguish between "Rush Hour" and "Not Rush Hour" deliveries.

# %%
helper_utils.plot_rush_hour(data_df, X)

# %% [markdown]
# ## Split the dataset into train, test and validation subsets

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
X_test, X_val, y_test, y_val = train_test_split(X_test, y_test, train_size=0.5)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"X_val dataset shape: {X_val.shape}")

# %% [markdown]
# ## Build the neural network

# %%
# Get cpu, gpu or mps device for training
device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using {device} device!\n")


# %% [markdown]
# We will build a neural network with two hidden layers to capture the complex relationships between all our input features.

# %%
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            # Input layer (Linear): 4 input features, 64 output features
            nn.Linear(in_features=4, out_features=64),
            # First ReLU activation function
            nn.ReLU(),
            # Hidden layer (Linear): 64 inputs, 32 outputs
            nn.Linear(in_features=64, out_features=32),
            # Second ReLU activation function
            nn.ReLU(),
            # Output layer (Linear): 32 inputs, 1 output (the prediction)
            nn.Linear(in_features=32, out_features=1)
            )

    def forward(self, x):
        x = self.network(x)

        return x


# %%
model = NeuralNetwork().to(device)
print(model)


# %% [markdown]
# ## Train the model

# %%
def train(X, y, model, loss_function, optimizer):
    model.train()
    X, y = X.to(device), y.to(device)

    # Forward pass: Make predictions
    y_pred = model(X)

    # Calculate the loss
    loss = loss_function(y_pred, y)

    # Zero the gradients
    optimizer.zero_grad()

    # Backward pass: Compute gradients
    loss.backward()

    # Update the model's parameters
    optimizer.step()

    return loss.item()

def validation(X, y, model, loss_function):
    model.eval()

    with torch.no_grad():
        X, y = X.to(device), y.to(device)
        y_pred = model(X)
        loss = loss_function(y_pred, y)

    return loss.item()


# %%
# Define the optimizer (Stochastic Gradient Descent)
optimizer = optim.SGD(model.parameters(), lr=0.01)
# Define the loss function (Mean Squared Error for regression)
loss_function = nn.MSELoss()

epochs = 30000
history = {"loss": [], "val_loss": []}

# Loop through the specified number of epochs
for epoch in range(epochs):
    start_time = datetime.now()
    # Calculate the train loss
    loss = train(X_train, y_train, model, loss_function, optimizer)
    # Calculate the validation loss
    val_loss = train(X_train, y_train, model, loss_function, optimizer)
    stop_time = datetime.now()

    # Every 1000 epochs, record the loss and print the progress
    if (epoch + 1) % 1000 == 0:
        history["loss"].append(loss)
        history["val_loss"].append(val_loss)
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"\telapsed time: {(stop_time - start_time).total_seconds():.3f}s - loss: {loss:.4f} - val_loss: {val_loss:.4f}")

# %%
x_range = [i for i in range(1000, epochs+1, 1000)]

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
# A simple yet powerful way to do this for a regression task is to plot the model's predictions against the actual target values. We will create a scatter plot, **Actual Delivery Times (x-axis) vs. Predicted Delivery Times (y-axis)**. If the model is accurate, the points on the plot should form a tight cluster along a straight diagonal line. The closer the points are to this line, the better our model's predictions are.

# %%
# Put the model in eval mode
model.eval()

# Disable gradient calculation for efficient predictions
with torch.no_grad():
    # Perform a forward pass to get model predictions
    y_pred = model(X_test.to(device))

# Plot predictions vs. actual targets to evaluate performance
helper_utils.plot_model_predictions(y_pred.to("cpu"), y_test)
