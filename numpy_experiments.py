# This file is for experimenting with Python and NumPy
import numpy as np

# Vectorization demo: comparing vectorized vs for-loop dot product
import time

# Create two large random arrays
a = np.random.rand(100000)
b = np.random.rand(100000)

# Vectorized version using numpy dot
tic = time.time()
c = np.dot(a, b)
toc = time.time()

print(c)
print("Vectorized version:" + str(1000*(toc-tic)) + "ms")

# For loop version
c = 0
tic = time.time()
for i in range(100000):
	c += a[i]*b[i]
toc = time.time()

print(c)
print("For loop:" + str(1000*(toc-tic)) + "ms")
