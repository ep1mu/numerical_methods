import matplotlib.pyplot as plt
import numpy as np
def main():
    f = lambda x: np.exp(x)
    nodos = [0, 0.5, 1, 1.5, 2, 2.5, 3]
    f_nodos = [f(x) for x in nodos]
    pol_l = picewise_lagrange(nodos, f_nodos, 2)
    pol_n = picewise_newton(nodos, f_nodos, 2)
    print(np.isclose(pol_l(2.73),pol_n(2.73)))
    # print(pol(0))
    # print(pol(1))
    # print(pol(2))
    # print(pol(3))
    # print(pol(1.5))
    # x = np.linspace(0,3,301)
    # plt.figure(figsize=(8,6))
    # plt.plot(x,pol_l(x),linestyle='--', color='black',linewidth=0.8)
    # plt.plot(x,f(x),linestyle='-', color='red',linewidth=0.8)
    # plt.show()

def lagrange(nodos, f_nodos):
    if len(nodos) != len(f_nodos):
        raise ValueError("La cantidad de nodos y valores de la función debe ser la misma.")
    def p(x):
        resultado = 0
        for i in range(len(nodos)):
            termino = f_nodos[i]
            for j in range(len(nodos)):
                if i != j:
                    termino *= (x-nodos[j])/(nodos[i]-nodos[j])
            resultado += termino
        return resultado
    return p

def picewise_lagrange(nodos, f_nodos, intervalos):
    if len(nodos) != len(f_nodos) or (len(nodos)-1) % intervalos != 0:
        raise ValueError("Error.")
    h = (len(nodos)-1)//intervalos
    polinomios = []
    for i in range(intervalos):
        polinomio = lagrange(nodos[i*h:i*h+h+1], f_nodos[i*h:i*h+h+1])
        tramo = (nodos[i*h],nodos[i*h+h])
        polinomios.append((tramo, polinomio))
    def p(x):
        x = np.asarray(x)
        if x.ndim == 0:
            for tramo, polinomio in polinomios:
                if tramo[0] <= x <= tramo[1]:
                    return polinomio(x)
            # Esto es por si queremos extrapolar
            if x < polinomios[0][0][0]:
                return polinomios[0][1](x)
            return polinomios[-1][1](x)
        return [p(xi) for xi in x]
    return p


def divided_differences(nodos, f_nodos):
    if len(nodos) != len(f_nodos):
            raise ValueError("La cantidad de nodos y valores de la función debe ser la misma.")
    if len(set(nodos)) != len(nodos):
        raise ValueError("No puede haber nodos repetidos")
    
    matrix = np.zeros((len(nodos), len(nodos)))
    matrix[:, 0] = f_nodos
    for j in range(1, len(nodos)):
        for i in range(len(nodos)-j):
            matrix[i,j] = (matrix[i+1,j-1]-matrix[i,j-1])/(nodos[i+j]-nodos[i])
    return matrix


def newton(nodos, f_nodos):
    if len(nodos) != len(f_nodos):
        raise ValueError("La cantidad de nodos y valores de la función debe ser la misma.")
    def p(x):
        resultado = 0
        coef = divided_differences(nodos,f_nodos)[0,:]
        for i in range(len(nodos)):
            termino = coef[i]
            for j in range(i):
                termino *= (x-nodos[j])
            resultado += termino
        return resultado
    return p


def picewise_newton(nodos, f_nodos, intervalos):
    if len(nodos) != len(f_nodos) or (len(nodos)-1) % intervalos != 0:
        raise ValueError("Error.")
    h = (len(nodos)-1)//intervalos
    polinomios = []
    for i in range(intervalos):
        polinomio = newton(nodos[i*h:i*h+h+1], f_nodos[i*h:i*h+h+1])
        tramo = (nodos[i*h],nodos[i*h+h])
        polinomios.append((tramo, polinomio))    
    def p(x):
        x = np.asarray(x)
        if x.ndim == 0:
            for tramo, polinomio in polinomios:
                if tramo[0] <= x <= tramo[1]:
                    return polinomio(x)
            # Si queremos extrapolar
            if x < polinomios[0][0][0]:
                return polinomios[0][1](x)
            return polinomios[-1][1](x)
        return[p(xi) for xi in x]
    return p


main()