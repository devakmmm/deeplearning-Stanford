"""
===============================================================================
CALORIES.PY - NumPy Broadcasting Tutorial
===============================================================================

This file demonstrates NumPy BROADCASTING - a powerful feature that allows
operations on arrays of different shapes without explicit loops.

REAL-WORLD EXAMPLE:
We have nutrition data for 4 foods (columns) and 3 nutrients (rows):
- Row 0: Carbs (in grams)
- Row 1: Proteins (in grams)  
- Row 2: Fats (in grams)

Columns represent: Apple, Beef, Eggs, Potatoes

GOAL: Calculate what PERCENTAGE each nutrient contributes to total calories
      for each food.
===============================================================================
"""

import numpy as np

# ============================================================================
# STEP 1: Create the Data Matrix
# ============================================================================
# Shape: (3 rows, 4 columns) = (3 nutrients, 4 foods)
#
#              Apple  Beef   Eggs  Potatoes
# Carbs:       56.0   0.0    4.4   68.0
# Proteins:    1.2    104.0  52.0  8.0
# Fats:        1.8    135.0  99.0  0.9

A = np.array([[56.0, 0.0, 4.4, 68.0],      # Carbs
              [1.2, 104.0, 52.0, 8.0],      # Proteins
              [1.8, 135.0, 99.0, 0.9]])     # Fats
print("A (data array):\n", A)
print("Shape of A:", A.shape)  # (3, 4)

# ============================================================================
# STEP 2: Sum Each Column (Get Total Per Food)
# ============================================================================
# axis=0 means "sum along rows" → collapse rows into one row
# axis=1 would mean "sum along columns" → collapse columns into one column
#
# Visual:
#   [[56,  0,   4.4, 68 ],
#    [1.2, 104, 52,  8  ],     axis=0 (sum down)
#    [1.8, 135, 99,  0.9]]        ↓
#   ─────────────────────
#    [59, 239, 155.4, 76.9]  ← Result: total calories per food

cal = A.sum(axis=0)
print("\ncal (column sums):", cal)
print("Shape of cal:", cal.shape)  # (4,) - a 1D array!

# ============================================================================
# STEP 3: Calculate Percentage Using BROADCASTING
# ============================================================================
# 
# THE PROBLEM:
# We want to divide each column of A by its corresponding sum in cal.
# But A is (3, 4) and cal is (4,) - different shapes!
#
# THE SOLUTION: BROADCASTING!
# Reshape cal from (4,) to (1, 4), then divide.
#
# ============================================================================

# First, let's see what cal.reshape(1, 4) does:
# 
# BEFORE reshape:  cal = [59, 239, 155.4, 76.9]     Shape: (4,)
# AFTER reshape:   cal = [[59, 239, 155.4, 76.9]]   Shape: (1, 4)
#
# Why reshape? To make broadcasting work properly!

print("\ncal.reshape(1, 4) =", cal.reshape(1, 4))
print("Shape after reshape:", cal.reshape(1, 4).shape)  # (1, 4)

# ============================================================================
# HOW BROADCASTING WORKS HERE:
# ============================================================================
#
# A has shape:              (3, 4)
# cal.reshape(1,4) has:     (1, 4)
#                            ↓
# Broadcasting stretches:   (3, 4)  ← The (1,4) gets "copied" 3 times!
#
# Visual:
#
# A (3×4):                    cal.reshape(1,4) broadcasted to (3×4):
# [[56,  0,   4.4, 68 ],      [[59, 239, 155.4, 76.9],
#  [1.2, 104, 52,  8  ],  ÷   [59, 239, 155.4, 76.9],   ← Same row repeated!
#  [1.8, 135, 99,  0.9]]      [59, 239, 155.4, 76.9]]
#
# Result: Each element A[i,j] is divided by cal[j]
# ============================================================================

percentage = 100 * A / cal.reshape(1, 4)
print("\npercentage (% of column total):\n", percentage)

# ============================================================================
# INTERPRETING THE RESULTS:
# ============================================================================
# 
# For Apple (column 0):
#   - Carbs:    56/59   × 100 = 94.9%  of Apple's calories come from carbs
#   - Proteins: 1.2/59  × 100 = 2.0%   from proteins
#   - Fats:     1.8/59  × 100 = 3.1%   from fats
#
# Each column sums to 100% (approximately, due to rounding)
# ============================================================================

print("\nColumn sums (should be ~100):", percentage.sum(axis=0))

# ============================================================================
# KEY TAKEAWAYS:
# ============================================================================
# 1. axis=0: operate along rows (result has fewer rows)
# 2. axis=1: operate along columns (result has fewer columns)
# 3. reshape(1, n): converts 1D array to row vector for broadcasting
# 4. reshape(n, 1): converts 1D array to column vector for broadcasting
# 5. Broadcasting avoids explicit for-loops → MUCH faster!
# ============================================================================
