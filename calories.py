import numpy as np

# Create a 3x4 numpy array representing some data (e.g., calories in different foods)
A = np.array([[56.0, 0.0, 4.4, 68.0],
              [1.2, 104.0, 52.0, 8.0],
              [1.8, 135.0, 99.0, 0.9]])
print("A (data array):\n", A)

# Sum each column (axis=0) to get total for each food type
cal = A.sum(axis=0)
print("cal (column sums):", cal)

# Calculate percentage contribution of each entry to its column total
"""
cal is originally a 1D array with shape (4,):
    [  59.  239.  155.4  76.9 ]

cal.reshape(1, 4) changes it to a 2D array with shape (1, 4):
    [[  59.  239.  155.4  76.9 ]]

This is needed for broadcasting so that when we divide A (which is shape (3, 4)) by cal.reshape(1, 4),
NumPy divides each row of A by the corresponding value in cal for each column.

Visual example:
If A is:
[[a11, a12, a13, a14],
 [a21, a22, a23, a24],
 [a31, a32, a33, a34]]

and cal.reshape(1, 4) is:
[[c1, c2, c3, c4]]

Then A / cal.reshape(1, 4) is:
[[a11/c1, a12/c2, a13/c3, a14/c4],
 [a21/c1, a22/c2, a23/c3, a24/c4],
 [a31/c1, a32/c2, a33/c3, a34/c4]]
"""
percentage = 100 * A / cal.reshape(1, 4)
print("percentage (% of column total):\n", percentage)
