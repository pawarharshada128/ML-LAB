# Select any real-world dataset of your choice and study the data properly. Choose suitable input features and target variables for both classification and regression problems. Apply the first four machine learning algorithms taught in class to both problems. Perform the required data preprocessing, train and test the models, compare their results using suitable evaluation measures, and find which algorithm gives the best performance for classification and regression.


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report,precision_score, recall_score, f1_score
# from sympy import true


df=pd.read_csv("titanic-Dataset.csv")

print(df.head())
print(df.info())
print(df.tail())
print(df.shape)
print(df.describe())

print(df.isnull().sum())
df["Age"]=df["Age"].fillna(df["Age"].mean())
df["Embarked"]=df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop(columns=["Cabin"])
print(df.isnull().sum())

df.drop_duplicates(inplace=True)
# # plot histogram of age
# plt.figure(figsize=(8,5))
# plt.hist(df["Age"],bins=20)
# plt.title("Distribution of age")
# plt.xlabel("age")
# plt.ylabel("Frequency")
# plt.show()

# #plot count plot of survival
# plt.figure(figsize=(6, 4))
# plt.countplot(x="Survived", data=df)
# plt.title("Survival Count")
# plt.show()


X=df[["Pclass", "Age", "SibSp", "Parch", "Fare"]]
y=df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


#Logistic Regression
model1=LogisticRegression()

model1.fit(X_train, y_train)

y_pred1=model1.predict(X_test)

result=pd.DataFrame({"Actual":y_test.values,"Predicted":y_pred1})

print(result)


# # plot confusion matrix for logistic regression model
# sns.heatmap(
#     cm,
#     annot=True,
#     fmt="d",
#     xticklabels=["Not Survived", "Survived"],
#     yticklabels=["Not Survived", "Survived"]
# )

# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.title("Titanic Classification - Logistic Regression")
# plt.show()


#navibayes

model2=GaussianNB()

model2.fit(X_train, y_train)
y_pred2=model2.predict(X_test)

result=pd.DataFrame({"Actual":y_test.values,"Predicted":y_pred2})

print(result)

print("Classification Report for Logistic Regression Model:",classification_report(y_test, y_pred1))
cm=confusion_matrix(y_test, y_pred1)
print("Confusion Matrix for Logistic Regression Model:",cm)

# # plot confusion matrix for naive bayes model
# sns.heatmap(
#     cm,
#     annot=True,
#     fmt="d",
#     xticklabels=["Not Survived", "Survived"],
#     yticklabels=["Not Survived", "Survived"]
# )

# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.title("Titanic Classification - Naive Bayes")
# plt.show()


#comparison of logistic regression and navibayes

print("Accuracy for logistic regression Model:", accuracy_score(y_test, y_pred1)*100)
print("Accuracy for naive bayes Model:", accuracy_score(y_test, y_pred2)*100)


#linear Regression 

X_reg=df[["Pclass", "Age", "SibSp", "Parch", "Fare"]]
y_reg=df["Fare"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

model3=LinearRegression()

model3.fit(X_train_reg, y_train_reg)
y_pred3=model3.predict(X_test_reg)

result=pd.DataFrame({"Actual":y_test_reg.values,"Predicted":y_pred3})
print(result)
print("mean absolute error for linear regression model:", mean_absolute_error(y_test_reg, y_pred3))
print("mean squared error for linear regression model:", mean_squared_error(y_test_reg, y_pred3))
print("r2 score for linear regression model:", r2_score(y_test_reg, y_pred3))
print("Root mean square error for linear regression model:", np.sqrt(mean_squared_error(y_test_reg, y_pred3)))

# Scatter Plot
plt.scatter(X_test_reg["Fare"], y_test_reg, color="blue", label="Actual Data")
plt.plot(X_test_reg["Fare"], y_pred3, color="red", linewidth=2, label="Regression Line")
plt.xlabel("Fare")
plt.ylabel("Fare")
plt.title("Linear Regression")
plt.show()