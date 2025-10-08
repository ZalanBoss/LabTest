import numpy as np


def gauss_seidel(A, b, iter_num):
    x = np.zeros(b.size)

    n = b.size
    for i in range(iter_num):
        for j in range(n):
            acc = 0
            for k in range(n):
                if k != j:
                    acc += A[j, k]*x[k]

            x[j] = (b[j] - acc) / A[j, j]

    return x

A = np.array([[2,1], [1,-2]])
b = np.array([3, -1])

