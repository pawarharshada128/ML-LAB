import matplotlib.pyplot as plt
import pandas as pd

df=pd.read_csv("Cancer_Data.csv")
print(df.head())
# plt.hist(df['radius_mean'], bins=10, edgecolor='black' ,color='yellow')
# plt.title("Histogram of Radius Mean")
# plt.xlabel("Radius Mean")
# plt.ylabel("Frequency")
# plt.show()


# plt.pie(df['diagnosis'].value_counts(), labels=df['diagnosis'].unique(), autopct='%1.1f%%', startangle=90)
# plt.title("Pie Chart of Diagnosis")
# plt.show()


plt.bar(diagnosis_counts.index, diagnosis_counts.values, color=['blue', 'orange'])
plt.title("Bar Chart of Diagnosis")
plt.xlabel("Diagnosis")
plt.ylabel("Count")
plt.show()

# Marks=[10,20,32,12,15,18,22,25,30,35]

# plt.hist(Marks, bins=5, edgecolor='black' ,color='yellow')
# plt.title("Student Marks")
# plt.xlabel("Marks")
# plt.ylabel("Frequency")
# plt.show()



