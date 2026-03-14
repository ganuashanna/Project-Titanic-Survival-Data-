# Report on titanic survival dataset
#import all required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
#load the dataset
df = pd.read_csv(r"C:\Users\Karti\OneDrive\Desktop\Semester02\foundation of data science II\Titanic-Dataset.csv")

# Display dataset info
print("\n--- Dataset Info ---")
print("First 5 rows (head):\n", df.head())
print("\nShape of dataset:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nInfo:")
df.info()

#data cleaning and preprocessing
#fill missing values
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
#drop unnecessary columns
df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)
#convert categorical variables to numerical variables for Embarked
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
#visualization
plt.title("Survival Rate by Gender")
plt.bar(['Male', 'Female'], [df[df['Sex'] == 'male']['Survived'].mean(), df[df['Sex'] == 'female']['Survived'].mean()])
plt.show()
plt.title("Survival Rate by Class")
plt.bar(['1st', '2nd', '3rd'], [df[df['Pclass'] == 1]['Survived'].mean(), df[df['Pclass'] == 2]['Survived'].mean(), df[df['Pclass'] == 3]['Survived'].mean()])
plt.show()

#convert categorical variable for Sex to numerical so our model can train
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Age Distribution by Survival
plt.figure()
plt.title("Age Distribution by Survival")
plt.hist(df[df['Survived'] == 0]['Age'].dropna(), bins=25, alpha=0.6, color='red', label='Did Not Survive')
plt.hist(df[df['Survived'] == 1]['Age'].dropna(), bins=25, alpha=0.6, color='green', label='Survived')
plt.xlabel("Age")
plt.ylabel("Count")
plt.legend()
plt.show()

# Fare Distribution by Survival
plt.figure()
plt.title("Fare Distribution by Survival")
plt.hist(df[df['Survived'] == 0]['Fare'].dropna(), bins=35, alpha=0.6, color='red', label='Did Not Survive')
plt.hist(df[df['Survived'] == 1]['Fare'].dropna(), bins=35, alpha=0.6, color='green', label='Survived')
plt.xlabel("Fare (£)")
plt.ylabel("Count")
plt.legend()
plt.show()

# Survival Rate by Embarkation Port
plt.figure()
plt.title("Survival Rate by Embarkation Port")
port_survival = [
    df[df['Embarked'] == 0]['Survived'].mean(), # Southampton
    df[df['Embarked'] == 1]['Survived'].mean(), # Cherbourg
    df[df['Embarked'] == 2]['Survived'].mean()  # Queenstown
]
plt.bar(['Southampton (S)', 'Cherbourg (C)', 'Queenstown (Q)'], port_survival, color=["blue", "purple", "orange"])
plt.ylabel("Survival Rate")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 6))
plt.title("Correlation Heatmap")
num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
sns.heatmap(df[num_cols].corr(), annot=True, cmap="RdYlGn", fmt=".2f")
plt.show()

# Survival Rate by Age Group
df_temp = df.copy()
df_temp["AgeGroup"] = pd.cut(df_temp["Age"], bins=[0, 12, 18, 35, 60, 100], labels=["Child", "Teen", "Adult", "Middle-Aged", "Senior"])
age_surv = df_temp.groupby("AgeGroup", observed=True)["Survived"].mean()
plt.figure()
plt.title("Survival Rate by Age Group")
plt.bar(age_surv.index.astype(str), age_surv.values, color=["green", "blue", "purple", "orange", "red"])
plt.ylabel("Survival Rate")
plt.show()
#split the data into training and testing sets
X = df.drop('Survived', axis=1)
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Initialize models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# Train and evaluate each model
for name, model in models.items():
    print(f"\n================ {name} ================")
    #train the model
    model.fit(X_train, y_train)
    #make predictions
    y_pred = model.predict(X_test)
    #evaluate the model
    print("Accuracy:", accuracy_score(y_test, y_pred)) 
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))