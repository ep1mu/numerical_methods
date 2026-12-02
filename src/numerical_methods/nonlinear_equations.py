import numpy as np

def main():
    f = lambda x: 6*np.sin(x) - 4
    df = lambda x: 6*np.cos(x)
    hist, iterations = bisection(0,2,f)
    print(iterations)
    print(hist)
    
    hist1, iterations1 = secant(0,2,f)
    print(iterations1)
    print(hist1)

    hist2, iterations2 = newton_raphson(0,f,df)
    print(iterations2)
    print(hist2)

    hist3, iterations3 = regula_falsi(0,2,f)
    print(iterations3)
    print(hist3)

def bisection(a, b, f, tol=1e-5): # We dont need max_iter in bisection method
    # We can calculate the iterations needed in this method:
    # iter >= log_2((b-a)/tol) - 1
    historial = []
    iter = 0
    # Check the initial interval
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise ValueError("No se puede aplicar el método de bisección.")
    if fa == 0:
        return [a], iter
    if fb == 0:
        return [b], iter
    while True:
        x_medio = (a + b) / 2
        fm = f(x_medio)
        historial.append(x_medio)
        iter += 1
        # Stopping criteria
        if (b - a) / 2 < tol or fm == 0:
            break
        # Update the interval
        if fa * fm < 0:
            b = x_medio
            fb = fm
        else:
            a = x_medio
            fa = fm
    return historial, iter

def secant(a, b, f, tol=1e-5, max_iter=1000, historial=None, iter=None):
    historial = [a, b]
    iter = 0
    while iter < max_iter:
        fx0 = f(historial[-2])
        fx1 = f(historial[-1])
        if fx1 == fx0:
            raise ZeroDivisionError("Division by zero.")
        x_new = historial[-1] - (
            (historial[-1]-historial[-2])/(fx1-fx0)
        )*fx1
        historial.append(float(x_new))
        iter += 1
        if abs(historial[-1]-historial[-2]) < tol:
            break
    return historial, iter

def newton_raphson(x0, f, df, tol = 1e-5, max_iter = 1000):
    historial = []
    historial.append(x0)
    iter = 0
    while iter < max_iter:
        fx = f(historial[-1])
        dfx = df(historial[-1])
        x_new = historial[-1] - (fx/dfx)
        historial.append(float(x_new))
        iter += 1
        if abs(historial[-1]-historial[-2]) < tol or iter >= max_iter:
            break
    return historial, iter

def regula_falsi(a, b, f, tol = 1e-5, max_iter = 1000):
    historial = [a,b]
    iter = 0
    fa = f(a)
    fb = f(b)
    # Check the initial interval
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise ValueError("No se puede aplicar el método de bisección.")
    if fa == 0:
        return [a], iter
    if fb == 0:
        return [b], iter    
    while iter < max_iter:    
        x_new = b - (b-a)/(fb-fa)*fb
        historial.append(float(x_new))
        fnew = f(x_new)
        iter += 1
        if abs(historial[-1]-historial[-2]) < tol or fnew == 0:
            break
        else:
            if fa*fnew < 0:
                b = x_new
                fb = fnew
            else:
                a = x_new
                fa = fnew
    return historial, iter       
    



main()