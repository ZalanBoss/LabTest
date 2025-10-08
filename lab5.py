import numpy as np
import time

def gauss_seidel(A, b, iter_num):
    x = np.zeros(b.size)

    n = b.size
    for _ in range(iter_num):
        for j in range(n):
            
            #acc = 0
            #for k in range(n):
            #    if k != j:
            #        acc += A[j, k]*x[k]
            acc = np.dot(A[j], x) - A[j, j] * x[j]

            x[j] = (b[j] - acc) / A[j, j]

    return x

A = np.array([[2,1], [1,-2]])
b = np.array([3, -1])

epsilon = 1e-100
target = np.array([1,1])
i = 1


while True:

    current = gauss_seidel(A,b,i)
    if np.linalg.norm(current-target) < epsilon:
        print(f"After {i} iterations the value is within the range({epsilon}) of the actual value.")
        print(current)
        break
    else:
        i = i+1


A = np.array([[4.0, 1.0, 2.0],
              [3.0, 5.0, 1.0],
              [1.0, 1.0, 3.0]])
b = np.array([4.0, 7.0, 3.0])
print(gauss_seidel(A,b,100))
