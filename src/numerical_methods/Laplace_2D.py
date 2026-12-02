# Vamos a resolver -u''(x) = f(x) 
# con condiciones de contorno u(0) = u(1) = 0
import numpy as np
import matplotlib.pyplot as plt


def main():
    # Discretización del dominio
    x_min = 0
    x_max = 1
    y_min = 0
    y_max = 1
    h = 0.05
    dim = int(round(1/h))+1
    x = np.linspace(x_min, x_max, dim)
    y = np.linspace(y_min, y_max, dim)

    # Lo hacemos malla
    X,Y = np.meshgrid(x,y)

    # Definimos la función f(x) = (pi^2-1)e^x sin(pi y) - 2
    f = lambda x,y: (np.pi**2-1)*np.exp(x)*np.sin(np.pi*y) - 2

    # Definimos la funcion de la frontera x = 0
    fx0 = lambda x, y: np.sin(np.pi*y) + y
    
    # Definimos la funcion de la frontera x = 1
    fx1 = lambda x, y: np.e*np.sin(np.pi*y) + 1 + y
    
    # Definimos la funcion de la frontera y = 0
    fy0 = lambda x, y: x**2
    
    # Definimos la funcion de la frontera y = 1
    fy1 = lambda x, y: x**2 + 1
    
 

    # Ensamblamos la matriz
    B = -4*np.eye(dim)
    B += np.diag(np.ones(dim-1), k=1)
    B += np.diag(np.ones(dim-1), k=-1)
    I = np.eye(dim)
    Z = np.zeros((dim, dim))

    A_h = []
    for i in range (dim):
        fila = []
        for j in range(dim):
            if i == j:
                fila.append(B)
            elif abs(i-j) == 1:
                fila.append(I)
            else:
                fila.append(Z)
        A_h.append(fila)
    A = np.block(A_h)
    
    # Matriz de posiciones
    indices = np.arange(dim**2).reshape(dim, dim)
    interior = indices[1:-1,1:-1].flatten()
    frontera = np.setdiff1d(indices, interior)

    # Matriz A de nodos interiores
    A_int = A[np.ix_(interior, interior)]

    # Matriz A de nodos que tienen vecinos nodos frontera
    A_intF =  A[np.ix_(interior, frontera)]

    # Ensamblamos el término independiente
    f_h = f(X,Y).flatten()

    # Valor de los nodos frontera
    G = np.zeros((dim, dim))
    G[:, 0] = fx0(X[:, 0], Y[:, 0])
    G[:, -1] = fx1(X[:, -1], Y[:, -1])
    G[0, :] = fy0(X[0, :], Y[0, :])
    G[-1, :] = fy1(X[-1, :], Y[-1, :])
    G_h = G.flatten()
    G_int = G_h[frontera]

    # Aplicamos las condiciones
    F = -(h**2)*f_h[interior.flatten()] - A_intF @ G_int


    # Resolvemos el error
    solGS, it = Gauss_Seidel(A_int, F)
    print(f"Numero de iteraciones realizadaas son {it}.")

    # Reconstruimos la matriz solucion
    U = G.copy()
    U[1:-1,1:-1] = solGS.reshape(dim-2, dim-2)

    #Dibujamos la solucion numerica
    plt.figure(figsize=(8, 6))
    plt.contourf(X, Y, U, levels=30, cmap="viridis")
    plt.colorbar(label="u(x,y)")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Solución numérica de la ecuación de Poisson")

    plt.show()

    # Dibujamos el error
    U_exacta = np.exp(X)*np.sin(np.pi*Y) + X**2 + Y

    Error = np.abs(U - U_exacta)
    print(np.max(Error))
    plt.figure(figsize=(8, 6))

    plt.contourf(X, Y, Error, levels=30, cmap="inferno")
    plt.colorbar(label="Error absoluto")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Error absoluto de la solución numérica")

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
def Gauss_Seidel(matriz, termino_indep, tol=1e-8, max_iter=10000):
    D = np.diag(np.diag(matriz))
    L = -np.tril(matriz, k = -1)
    U = -np.triu(matriz, k = 1)
    x = np.zeros(len(termino_indep))
    iter = 0
    while iter < max_iter+1:
        x_bis =  np.linalg.inv(D-L)@((U)@x + termino_indep)
        error = np.linalg.norm(x_bis-x, ord = np.inf)
        iter += 1
        if error < tol:
            break
        x = x_bis
    return x_bis, iter
    

main()