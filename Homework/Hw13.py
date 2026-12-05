#!/usr/bin/env python
# coding: utf-8

# In[26]:


import numpy as np

#Question 1 + 2
def build_A(m, alpha):
    n = m - 1
    return (np.diag(np.full(n, 1 - 2 * alpha))
            + np.diag(np.full(n - 1, alpha), 1)
            + np.diag(np.full(n - 1, alpha), -1))

def qr_eigenvalues(A, shift=0, tol=1e-12, max_iter=100000):
    n = A.shape[0]
    Ak = A + shift * np.eye(n)
    success = False
    for i in range(max_iter):
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
        if np.linalg.norm(Ak - np.diag(np.diag(Ak))) < tol:
            success = True
            break
    if not success and shift < 3:
        print("QR failed to converge. Attempting again with a shift.")
        return qr_eigenvalues(A, shift + 1, tol, max_iter)
    return np.sort(np.diag(Ak) - shift)

def driver1():
    m = 11
    i = np.arange(1, m)

    for label, alpha in [("(a)", 1/4), ("(b)", 1/2), ("(c)", 3/4)]:
        A = build_A(m, alpha)
        lam_qr = qr_eigenvalues(A)
        lam_exact = np.sort(1 - 4*alpha * (np.sin(i*np.pi/(2*m))) ** 2)
        rho = np.max(np.abs(lam_qr))
        print(f"{label} alpha = {alpha}")
        print("  QR iteration :", np.round(lam_qr, 6))
        print("  closed form  :", np.round(lam_exact, 6))
        print(f"  max diff = {np.max(np.abs(lam_qr - lam_exact)):.2e}")
        print(f"  rho(A) = {rho:.4f} ->", "stable" if rho < 1 else "unstable")

#Question 3
def build_B(n):
    i = np.arange(1,n+1)
    j = np.arange(1,n+1)
    A = 1 / (i[:, None] + j[None, :] - 1)
    return A

def power_method(A, x0=None, tol=1e-10, max_iter=10000):
    """Power method for the dominant eigenpair of A.

    Returns (eigenvalue, eigenvector, iterations).
    """
    n = A.shape[0]
    if x0 is None:
        rng = np.random.default_rng()
        x0 = rng.random((n,1)) - rng.random((n,1))
        #print(x0)
    x = x0 / np.linalg.norm(x0)
    lam = 0.0

    for k in range(1, max_iter + 1):
        #print(A.shape, x.shape)
        y = A @ x
        #print(x.shape, y.shape)
        lam_new = (x.T @ y).item()
        x = y / np.linalg.norm(y)
        if abs(lam_new - lam) < tol * abs(lam_new):
            return lam_new, x, k
        lam = lam_new

    return lam_new, x, max_iter


def driver2():
    n = np.arange(4,60,4)
    n=[16]
    for i in n:
        A = build_B(i)
        A_inv = np.linalg.inv(A)
        lam_exact, v_exact = np.linalg.eig(A)
        lam_exact = np.sort(lam_exact)
        lam, x, iterations = power_method(A)
        lamn, xn, iterations2 = power_method(A_inv)
        lamn = 1/lamn

        print(f"Power Method converges to {lam} in {iterations} iterations for n = {i}")
        print(f"The true value is {lam_exact[-1]}")
        print(f"Power Method finds the smallest eigenvalue to be {lamn} in {iterations2} iterations")
        print(f"The true value is {lam_exact[1]}")
        print(f"Power Method is off by a factor of {lamn / lam_exact[1]}")
    
#driver1()
driver2()


# In[ ]:




