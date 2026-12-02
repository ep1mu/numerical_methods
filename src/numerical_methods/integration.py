import numpy as np
def main():
    f = lambda x: np.exp(x)
    print(f"{trapezoidal(0,3,f)}\n")

def midpoint(a,b,f,intervalos=1):
    integral = 0
    h = (b-a)/intervalos
    for i in range(intervalos):
        integral += f(a+(i+(1/2))*h)
    return integral*h   

def trapezoidal(a,b,f,intervalos=1):
    integral = 0
    h = (b-a)/intervalos
    for i in range(intervalos):
        integral += f(a+i*h) + f(a+(i+1)*h)
    return integral*h/2

def simpson(a,b,f, intervalos=1):
    # m: number of subintervals (total)
    # We dont take in to account the subintervals formed 
    # with the midpoints
    integral = 0
    h = (b-a)/intervalos
    for i in range(2*intervalos+1):
        if i == 0 or i == 2*intervalos:
            integral += f(a+i*h/2)
        else:
            if i%2 == 0:
                integral += 2*f(a+i*h/2)
            else:
                integral += 4*f(a+i*h/2)
    return integral*h/6

main()