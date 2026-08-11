import matplotlib.pyplot as plt

student=["X","Y","Z"]
Marks=[10,20,32]
plt.bar(student,Marks ,color=['pink','black','orange'] )
plt.title("Student Marks")
plt.xlabel("Students")
plt.ylabel("Marks")
plt.show()