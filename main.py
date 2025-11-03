import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import pandas as pd

# define functions
x, y = sp.symbols('x y')

f_expr = x**2 + 2*x
g_expr = x**2 + y**2

f = sp.lambdify(x, f_expr, 'numpy')
g = sp.lambdify((x, y), g_expr, 'numpy')

# exact derivatives
f_prime_expr = sp.diff(f_expr, x)
g_x_expr = sp.diff(g_expr, x)
g_y_expr = sp.diff(g_expr, y)

f_prime = sp.lambdify(x, f_prime_expr, 'numpy')
g_x = sp.lambdify((x, y), g_x_expr, 'numpy')
g_y = sp.lambdify((x, y), g_y_expr, 'numpy')


# finite difference formulas (f(x+h) - f(x-h)) / (2h)
def finite_diff_1D(f, x0, h):
    return (f(x0 + h) - f(x0 - h)) / (2 * h)

def finite_diff_2D(g, x0, y0, h):
    gx = (g(x0 + h, y0) - g(x0 - h, y0)) / (2 * h)
    gy = (g(x0, y0 + h) - g(x0, y0 - h)) / (2 * h)
    return gx, gy


# compare exact and numerical derivatives
def derivative_accuracy():
    x0 = 1.0
    y0 = 1.0

    h_values = np.logspace(-1, -8, 8)
    errors_f = []
    errors_gx = []
    errors_gy = []

    exact_fx = f_prime(x0)
    exact_gx = g_x(x0, y0)
    exact_gy = g_y(x0, y0)

    for h in h_values:
        approx_fx = finite_diff_1D(f, x0, h)
        approx_gx, approx_gy = finite_diff_2D(g, x0, y0, h)
        errors_f.append(abs(approx_fx - exact_fx))
        errors_gx.append(abs(approx_gx - exact_gx))
        errors_gy.append(abs(approx_gy - exact_gy))

    df = pd.DataFrame({
        'h': h_values,
        'Error f\'(x)': errors_f,
        'Error g_x': errors_gx,
        'Error g_y': errors_gy
    })
    print(df.to_string(index=False))

    # plot error vs h
    plt.figure(figsize=(7, 5))
    plt.loglog(h_values, errors_f, 'o-', label="f'(x)")
    plt.loglog(h_values, errors_gx, 's-', label='g_x')
    plt.loglog(h_values, errors_gy, '^-', label='g_y')
    plt.xlabel('h')
    plt.ylabel('Absolute Error')
    plt.title('Finite Difference Accuracy')
    plt.legend()
    plt.grid(True, which='both', ls='--')
    plt.show()


# tangent line  y = f(x0) + f'(x0)(x - x0)
def plot_tangent_line():
    x0 = 1.0
    y0 = f(x0)
    slope = f_prime(x0)

    X = np.linspace(-3, 3, 200)
    plt.figure(figsize=(7, 5))
    plt.plot(X, f(X), label='f(x) = x² + 2x')
    plt.plot(X, y0 + slope*(X - x0), '--', label='tangent line')
    plt.scatter([x0], [y0], color='red')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Tangent Line at x₀ = 1')
    plt.legend()
    plt.grid(True)
    plt.show()


# tangent plane z = g(x0,y0) + g_x(x0,y0)(x - x0) + g_y(x0,y0)(y - y0)
def plot_tangent_plane():
    x0, y0 = 1.0, 1.0
    z0 = g(x0, y0)
    gx_val = g_x(x0, y0)
    gy_val = g_y(x0, y0)

    X = np.linspace(-2, 2, 40)
    Y = np.linspace(-2, 2, 40)
    X, Y = np.meshgrid(X, Y)
    Z = g(X, Y)

    Z_tangent = z0 + gx_val*(X - x0) + gy_val*(Y - y0)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z, alpha=0.6, cmap='viridis')
    ax.plot_surface(X, Y, Z_tangent, alpha=0.5, color='orange')
    ax.scatter(x0, y0, z0, color='red', s=50)
    ax.set_title('Tangent Plane to g(x,y) = x² + y² at (1,1)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    plt.show()


# run all
if __name__ == "__main__":
    derivative_accuracy()
    plot_tangent_line()
    plot_tangent_plane()
