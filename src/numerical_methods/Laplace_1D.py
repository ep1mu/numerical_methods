# Vamos a resolver -u''(x) = f(x) 
# con condiciones de contorno las que sean

import numpy as np
import matplotlib.pyplot as plt


def main():
    # Discretización del dominio
    x_min = 0
    x_max = 6*np.pi
    n_nodos = 50
    h = (x_max-x_min)/(n_nodos - 1)
    nodos = np.linspace(x_min, x_max, n_nodos)

    # Definimos la función f(x)f(x) = −1/64 e^{−x/8} (63 sin x + 16 cos x))
    f = lambda x: (-1/64)*np.exp(-x/8)*(63*np.sin(x)+16*np.cos(x))

    # Ensamblamos la matriz
    A_h = -2*np.eye(n_nodos)/(h**2)
    A_h += np.diag(np.ones(n_nodos-1), k=1)/(h**2)
    A_h += np.diag(np.ones(n_nodos-1), k=-1)/(h**2)


    # Ensamblamos el término independiente
    f_h = f(nodos)

    # Imponemos las condiciones 
    # 1. Condición en el extremo izquierdo (el primer punto, índice 0)
    A_h[0, :] = 0       # Ponemos toda la primera fila a ceros
    A_h[0, 0] = 1.0     # Ponemos un 1 en la diagonal
    f_h[0] = 0.0        # El término independiente es 0

    # 2. Condición en el extremo derecho (el último punto, índice N-1)
    A_h[n_nodos-1, :] = 0     # Ponemos toda la última fila a ceros
    A_h[n_nodos-1, n_nodos-1] = 1.0 # Ponemos un 1 en la diagonal
    f_h[n_nodos-1] = 0.0      # El término independiente es 0

    # Resolvemos el error
    sol, it = Jacobi(A_h, f_h)
    print(f"Numero de iteraciones realizadaas son {it}.")
    exacta = lambda x: np.exp(-x/8)*np.sin(x)
    sol_exacta = exacta(np.linspace(x_min, x_max, 10000))


    # Dibujamos la solucion numerica
    plt.figure(figsize=(8, 5))
    plt.plot(nodos, sol, color='b', label='Solución numérica (Jacobi)')
    plt.plot(np.linspace(x_min, x_max, 10000), exacta(np.linspace(x_min, x_max, 10000)), color='r', label='Solución exacta')
    plt.title('Perfil de la solución')
    plt.xlabel('x')
    plt.ylabel('Solucion')
    plt.grid(True)
    plt.legend()
    plt.show()





def Jacobi(matriz, termino_indep, tol=1e-8, max_iter=10000):
    D = np.diag(np.diag(matriz))
    L = -np.tril(matriz, k = -1)
    U = -np.triu(matriz, k = 1)
    x = np.zeros(len(termino_indep))
    iter = 0
    while iter < max_iter+1:
        x_bis =  np.linalg.inv(D)@((L + U)@x + termino_indep)
        error = np.linalg.norm(x_bis-x, ord = np.inf)
        iter += 1
        if error < tol:
            break
        x = x_bis
    return x_bis, iter

main()