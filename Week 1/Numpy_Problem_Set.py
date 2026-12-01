# imports numpy 
import numpy as np

# sets seed so that its reproducible
np.random.seed(42)

# creates a 5x5 array of numbers between 0 and 1 and prints original array
five_arr = np.random.random((5, 5))
print("Before: ", five_arr)

# finds the maximum and stores it
five_arr_max = np.max(five_arr)

# compares every element to maximum element and returns a 5x5 array of True and False
condition = five_arr == five_arr_max

# replaces all True values with 0
five_arr[condition] = 0

# prints updated array
print("After: ", five_arr)
