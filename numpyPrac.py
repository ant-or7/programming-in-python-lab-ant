# import numpy as np
# # arr1 = np.array([1, 2, 3, 4])
# # arr2 = np.array(['apple', 'banana', 'cherry'])
# # arr3 = np.array([1, 2, 3, 4], dtype='i4')
# # arr4 = np.array([1, 2, 3, 4], dtype=float)
# # print(arr1.dtype)
# # print(arr2.dtype)
# # print(arr3.dtype)
# # print(arr4.dtype)
# # print(type(arr2))
# # print(arr2.dtype)
# arr = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
# newarr1 = arr.reshape(4, 3)
# print(arr.shape)
# print(newarr1.shape)
# # print(arr)
# newarr2 = arr.reshape(2, 3, 2)
# print(newarr2.shape)
# # print(newarr1)
# # print(newarr2)

import pandas as pd

data ={ "calories": [420, 380, 390],

  "duration": [50, 40, 45]
}
#load data into a DataFrame object:​

df = pd.DataFrame(data)

# print(df)
#use a row index​
print(df.loc[0])
#use a list of indexes​

print(df.loc[[0, 2]])