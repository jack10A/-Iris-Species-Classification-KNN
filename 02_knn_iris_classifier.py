import pandas as pd

# --- Action Required: Update this path ---
file_path = '1) iris.csv'

# --- Step 1: Loading the Data ---
try:
    iris_data = pd.read_csv(file_path)
    
    print("--- Loading and Inspecting Iris Data ---")
    # Display the first 5 rows of the dataframe
    print("First 5 rows of the dataset:")
    print(iris_data.head())

    # Display a concise summary of the dataframe
    print("\nDataset Information:")
    iris_data.info()
    
    # Check the distribution of species
    print("\nSpecies Distribution:")
    print(iris_data['species'].value_counts())
    print("-" * 30)

except FileNotFoundError:
    print(f"Error: The file was not found at the path: {file_path}")
    print("Please make sure the file path is correct and run the code again.")
from sklearn.model_selection import train_test_split

# --- Step 2: Define Features and Target & Split Data ---
print("\n--- Preparing Data for Classification ---")

# Define our features (X) and target (y)
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
target = 'species'

X = iris_data[features]
y = iris_data[target]

# Split the dataset into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Print the shapes of the resulting datasets to confirm the split
print("Shape of X_train:", X_train.shape)
print("Shape of X_test:", X_test.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of y_test:", y_test.shape)
print("-" * 30)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- Step 3: Training the KNN Model ---
print("\n--- Training the KNN Model (K=3) ---")

# Initialize the K-Nearest Neighbors Classifier with K=3
# n_neighbors is the 'K' in KNN
knn = KNeighborsClassifier(n_neighbors=3)

# Train the model using our training data
knn.fit(X_train, y_train)

print("Model training complete.")
print("-" * 30)


# --- Step 4: Evaluating the Model (K=3) ---
print("\n--- Evaluating the Model (K=3) ---")

# Make predictions on the testing data
y_pred = knn.predict(X_test)

# Calculate the model's performance metrics
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(class_report)
print("-" * 30)    
# --- Step 5: Comparing Different Values of K ---
print("\n--- Comparing Results for Different K Values ---")

k_values = [3, 5, 7, 9, 11] # A list of different K values to test

for k in k_values:
    # Initialize and train the model for the current K value
    knn_loop = KNeighborsClassifier(n_neighbors=k)
    knn_loop.fit(X_train, y_train)
    
    # Make predictions and calculate accuracy
    y_pred_loop = knn_loop.predict(X_test)
    accuracy_loop = accuracy_score(y_test, y_pred_loop)
    
    # Print the result for the current K value
    print(f"Accuracy for K = {k}: {accuracy_loop:.4f}")

print("-" * 30)