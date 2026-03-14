**Titanic Survival Prediction**
This project analyzes the Titanic passenger dataset to build machine learning classification models that predict passenger survival. The workflow covers the entire machine learning pipeline: from exploratory data analysis (EDA) and data cleaning to model training and performance evaluation.  
1. Project Objective
The primary aim is to analyze passenger data and build models to predict whether a passenger survived the RMS Titanic disaster.  
2. Dataset Overview
The dataset was obtained from Kaggle and contains information on 891 passengers.  
Target Variable: Survived (0 = No, 1 = Yes).  
Key Features: Pclass (Ticket class), Sex, Age, SibSp/Parch (Family members), Fare, and Embarked.  
Statistical Insight: The survival rate in the dataset is 37.4%.  
3. Methodology
Exploratory Data Analysis (EDA)
Key findings from the analysis include:
Gender: Most women survived (over 70%), while most men did not.  
Socioeconomic Status: 1st Class passengers had a much higher survival chance (~60%) compared to 3rd Class (~25%).  
Age: Children were prioritized for survival, while seniors were at the highest risk.  
Data Preprocessing
To prepare the data for modeling, the following steps were taken:
Missing Values: Age was filled with the mean, and Embarked was filled with the mode ('S').  
Feature Selection: Columns like Name, Ticket, and Cabin were removed due to high uniqueness or missing values.  
Encoding: Categorical variables (Sex and Embarked) were converted into numerical values.  
Data Split: The data was split into 80% training and 20% testing sets.  
4. Model Performance
Three classification models were trained and compared based on accuracy:
Model Accuracy Precision Recall F1-Score
Logistic Regression 73.18% 0.72 0.72 0.72
Random Forest 72.07% 0.72 0.72 0.71
Decision Tree 62.57% 0.62 0.62
5. Conclusion
Logistic Regression was the most effective model for this dataset.  
Decision Tree underperformed, likely due to overfitting without depth constraints.  
The results reinforce historical patterns where gender and class were the most significant predictors of survival.  
Would you like me to generate the requirements.txt file for your repository based on the libraries mentioned in your report?
