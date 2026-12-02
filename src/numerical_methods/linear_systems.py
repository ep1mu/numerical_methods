import numpy as np
import warnings

def check_square_matrix(A):
    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be squared")

def check_dimension(A, b):
    if A.shape[0] != len(b):
        raise ValueError("Dimensions must be the same.")

def check_x0_dimension(x0, b):
    if x0 is not None and len(x0) != len(b):
        raise ValueError("x0 has incorrect dimension.")


def JOR(matriz, termino_indep, x0=None, w=1, tol=1e-7, max_iter=10000):
    check_square_matrix(matriz)
    check_dimension(matriz, termino_indep)
    check_x0_dimension(x0, termino_indep)
    
    D = np.diag(np.diag(matriz))
    invD = np.linalg.inv(D)
    L = -np.tril(matriz, k = -1)
    U = -np.triu(matriz, k = 1)
    n = len(termino_indep)
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    iter = 0
    historial = [x.copy()]
    
    while iter < max_iter:
        x_bis = ((1-w)*np.eye(n)+w*invD@(L + U))@x + w*invD@termino_indep
        historial.append(x_bis.copy())
        error = np.linalg.norm(x_bis-x, ord = np.inf)
        iter += 1
        if error < tol:
            break
        x = x_bis
    else:                                                 # nuevo
        warnings.warn(
            f"JOR no convergió en {max_iter} iteraciones (último incremento: {error:.2e}).",
            RuntimeWarning)
    return historial, iter


def SOR(matriz, termino_indep, x0=None, w=1, tol=1e-8, max_iter=10000):
    check_square_matrix(matriz)
    check_dimension(matriz, termino_indep)
    check_x0_dimension(x0, termino_indep)
    
    D = np.diag(np.diag(matriz))
    L = -np.tril(matriz, k = -1)
    U = -np.triu(matriz, k = 1)
    inv = np.linalg.inv(D-w*L)
    if x0 is None:
        x = np.zeros(len(termino_indep))
    else:
        x = x0.copy()
    iter = 0
    historial = [x.copy()]

    while iter < max_iter:
        x_bis =  inv@(((1-w)*D+w*U)@x + w*termino_indep)
        historial.append(x_bis.copy())
        error = np.linalg.norm(x_bis-x, ord = np.inf)
        iter += 1
        if error < tol:
            break
        x = x_bis
    else:                                                 # nuevo
        warnings.warn(
            f"JOR no convergió en {max_iter} iteraciones (último incremento: {error:.2e}).",
            RuntimeWarning)
    return historial, iter

