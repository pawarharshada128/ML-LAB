import matplotlib.pyplot as plt

student=["X","Y","Z"]
Marks=[10,20,32]
plt.plot(student,Marks ,color='g',marker='o',linewidth=3,markersize=4)
plt.title("Student Marks")
plt.xlabel("Students")
plt.ylabel("Marks")
plt.show()