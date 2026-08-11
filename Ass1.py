
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


df = pd.read_csv('Iris.csv')
df.info()
#to print first 5
print(df.head())

#to print last 5
print(df.tail())

#to print rows by column
print(df.shape)

#to  Check
# Number of rows
# Number of columns
# Data types
# Missing values we use info()
print(df.info())

#to check missing values total sum
print(df.isnull().sum())

#to check duplicate rows
print(df.duplicated().sum())

# to check data type
print(df.dtypes)


#Check Unique Values 
print(df["Species"].unique())

# #to check outliers

# df.boxplot(figsize=(8,5))
# plt.show()

#or
# import seaborn as sns

# sns.boxplot(data=df)
# plt.show()


# to print This shows

# Mean
# Standard Deviation
# Minimum
# Maximum
# Quartiles
print(df.describe())

# to rename column 
df.columns = [
    "Id",
    "Sepal_Length",
    "Sepal_Width",
    "Petal_Length",
    "Petal_Width",
    "Species"
]

#to remove one column
df=df.drop(columns="Id")

# #to remove multiple column
# df.drop(columns=["SepalLengthCm", "SepalWidthCm"], inplace=True)

print(df.info())

print(df.head())