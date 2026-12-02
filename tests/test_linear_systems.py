import pytest
from numerical_methods import JOR, SOR
import numpy as np



#--------Known solution and increment < tol--------#
@pytest.mark.parametrize("sol", [
    np.array([1., 1., 1.]),
    np.array([2., -1., 3.]),
    np.array([-2., 4., 1.])
])
def test_distintas_soluciones_JOR(sol):
    A = np.array([[10., 1., 1.],
                  [1., 10., 1.],
                  [1., 1., 10.]])

    b = A @ sol
    tol = 1e-7
    aprox, iteraciones = JOR(A, b, tol = tol)

    assert np.allclose(aprox[-1], sol, atol=1e-6)
    assert np.linalg.norm(aprox[-1] - aprox[-2], ord=np.inf) < tol


@pytest.mark.parametrize("sol", [
    np.array([1., 1., 1.]),
    np.array([2., -1., 3.]),
    np.array([-2., 4., 1.])
])
def test_distintas_soluciones_SOR(sol):
    A = np.array([[10., 1., 1.],
                      [1., 10., 1.],
                      [1., 1., 10.]])
    
    b = A @ sol
    tol = 1e-7
    aprox, iteraciones = SOR(A,b, tol = tol)
    
    assert np.allclose(sol, aprox[-1], atol=1e-6)
    assert np.linalg.norm(aprox[-1] - aprox[-2], ord=np.inf) < tol

#--------Different x0--------#

@pytest.mark.parametrize("x0", [
    np.array([0., 0., 0.]),
    np.array([2., -1., 3.]),
    np.array([-5., 4., 2.])
])

def test_different_x0_JOR(x0):
    A = np.array([[10., 1., 1.],
                  [1., 10., 1.],
                  [1., 1., 10.]])
    sol = np.array([1., 2., 3.])
    b = A @ sol

    aprox, iteraciones = JOR(A, b, x0=x0)

    assert np.allclose(aprox[-1], sol, atol=1e-6)

@pytest.mark.parametrize("x0", [
    np.array([0., 0., 0.]),
    np.array([2., -1., 3.]),
    np.array([-5., 4., 2.])
])

def test_different_x0_SOR(x0):
    A = np.array([[10., 1., 1.],
                  [1., 10., 1.],
                  [1., 1., 10.]])
    sol = np.array([1., 2., 3.])
    b = A @ sol

    aprox, iteraciones = SOR(A, b, x0=x0)

    assert np.allclose(aprox[-1], sol, atol=1e-6)

#--------Diagonal systems--------#
@pytest.mark.parametrize("A,b,sol",[
    (np.array([[2,0],[0,4]]), 
     np.array([2,8]),
     np.array([1,2])),
    
    (np.array([[3,0,0],[0,5,0],[0,0,7]]),
     np.array([3,10,21]),
     np.array([1,2,3])),
     
    (np.array([[1,0,0,0],[0,-2,0,0],[0,0,4,0],[0,0,0,8]]),
     np.array([1,-4,12,32]),
     np.array([1,2,3,4]))
    ])

def test_diagonal_JOR(A,b,sol):
    aprox, iteraciones = JOR(A,b)
    assert iteraciones == 2
    assert np.allclose(aprox[-1], sol, atol=1e-6)

@pytest.mark.parametrize("A,b,sol",[
    (np.array([[2,0],[0,4]]), 
     np.array([2,8]),
     np.array([1,2])),
    
    (np.array([[3,0,0],[0,5,0],[0,0,7]]),
     np.array([3,10,21]),
     np.array([1,2,3])),
     
    (np.array([[1,0,0,0],[0,-2,0,0],[0,0,4,0],[0,0,0,8]]),
     np.array([1,-4,12,32]),
     np.array([1,2,3,4]))
    ])
def test_diagonal_SOR(A,b,sol):
    aprox, iteraciones = SOR(A,b)
    assert iteraciones == 2
    assert np.allclose(aprox[-1], sol, atol=1e-6)

#--------Incompatible data--------#
def test_non_square_matrix_JOR():
    A = np.array([[1., 2., 3.],
              [4., 5., 6.]])
    b = np.array([1., 2.])

    with pytest.raises(ValueError):
        JOR(A, b)

def test_non_square_matrix_SOR():
    A = np.array([[1., 2., 3.],
              [4., 5., 6.]])
    b = np.array([1., 2.])

    with pytest.raises(ValueError):
        SOR(A, b)

def test_wrong_dimension_b_JOR():
    A = np.array([[4., 1.],
              [1., 4.]])
    b = np.array([1., 2., 3.])

    with pytest.raises(ValueError):
        JOR(A, b)

def test_wrong_dimension_b_SOR():
    A = np.array([[4., 1.],
              [1., 4.]])
    b = np.array([1., 2., 3.])

    with pytest.raises(ValueError):
        SOR(A, b)

#--------Max iter--------#
def test_warning_max_iter_JOR():
    A = np.array([[10., 1., 1.],
                      [1., 10., 1.],
                      [1., 1., 10.]])
    sol = np.array([1., 2., 3.])
    b = A @ sol
    with pytest.warns(RuntimeWarning):
        JOR(A, b, max_iter=2)

def test_warning_max_iter_SOR():
    A = np.array([[10., 1., 1.],
                      [1., 10., 1.],
                      [1., 1., 10.]])
    sol = np.array([1., 2., 3.])
    b = A @ sol    
    with pytest.warns(RuntimeWarning):
        SOR(A, b, max_iter=2)

#--------Different w--------#
@pytest.mark.parametrize("w", [0.5, 0.8, 1.0, 1.2])
def test_different_w_JOR(w):
    A = np.array([[10., 1., 1.],
                  [1., 10., 1.],
                  [1., 1., 10.]])
    sol = np.array([1., 2., 3.])
    b = A @ sol

    aprox, iteraciones = JOR(A, b, w=w)

    assert np.allclose(aprox[-1], sol, atol=1e-6)

@pytest.mark.parametrize("w", [0.5, 0.8, 1.0, 1.2])
def test_different_w_SOR(w):
    A = np.array([[10., 1., 1.],
                  [1., 10., 1.],
                  [1., 1., 10.]])
    sol = np.array([1., 2., 3.])
    b = A @ sol

    aprox, iteraciones = SOR(A, b, w=w)

    assert np.allclose(aprox[-1], sol, atol=1e-6)

#--------Incorrect dimensions of x0--------#
@pytest.mark.parametrize("x0", [
    np.array([0.]),                 # Dimensión 1
    np.array([0., 0., 0.]),         # Dimensión 3
    np.array([0., 0., 0., 0.])     # Dimensión 4
])
def test_wrong_dimension_x0_JOR(x0):
    A = np.array([[4., 1.],
                  [1., 4.]])
    b = np.array([5., 5.])

    with pytest.raises(ValueError):
        JOR(A, b, x0=x0)


@pytest.mark.parametrize("x0", [
    np.array([0.]),
    np.array([0., 0., 0.]),
    np.array([0., 0., 0., 0.])
])
def test_wrong_dimension_x0_SOR(x0):
    A = np.array([[4., 1.],
                  [1., 4.]])
    b = np.array([5., 5.])

    with pytest.raises(ValueError):
        SOR(A, b, x0=x0)