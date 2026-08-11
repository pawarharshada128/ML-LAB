import matplotlib.pyplot as plt

heights = [107,128,166,105,100,120,130,140,150,160]
weights = [30,40,50,60,70,80,90,100,110,120]
plt.scatter(heights,weights )
plt.xlabel("Height")
plt.ylabel("Weight")
plt.title("Scatter Plot of Height and Weight")
plt.show()
