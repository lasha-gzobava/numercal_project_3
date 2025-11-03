


# Activity Project 3

## Overview

This project demonstrates how to calculate and visualize **derivatives** using both **exact symbolic formulas** and **numerical finite differences**.
It includes three main parts:

* Comparing analytical vs numerical derivatives
* Drawing a tangent line to a 1D curve
* Drawing a tangent plane to a 3D surface

Everything is implemented in pure Python with 
* `NumPy`
* `SymPy`
* `Pandas`
* `Matplotlib`

---

## Code Explanation

### 1. Function Definitions

Two very simple mathematical functions are used to keep the code easy to follow:
$$
\
f(x) = x^{2} + 2x, \quad g(x, y) = x^{2} + y^{2}
\
$$



```python

f_expr = x**2 + 2*x        # single-variable function
g_expr = x**2 + y**2       # two-variable function
```


We convert SymPy symbolic expression to normal Python functions using `lambdify()`:
```python
f = sp.lambdify(x, f_expr, 'numpy')
g = sp.lambdify((x, y), g_expr, 'numpy')
```
The program uses **SymPy** to define these expressions and to automatically compute their exact derivatives.
```python
f_prime_expr = sp.diff(f_expr, x)
g_x_expr = sp.diff(g_expr, x)
g_y_expr = sp.diff(g_expr, y)
```

We also create Python functions for these derivatives:
```python
f_prime = sp.lambdify(x, f_prime_expr, 'numpy')
g_x = sp.lambdify((x, y), g_x_expr, 'numpy')
g_y = sp.lambdify((x, y), g_y_expr, 'numpy')
```
---

### 2. Finite Difference Implementation

The finite difference method estimates derivatives by comparing function values at small intervals:

```python
def finite_diff_1D(f, x0, h):
    return (f(x0 + h) - f(x0 - h)) / (2 * h)
```

For two variables, both partial derivatives are computed:

```python
def finite_diff_2D(g, x0, y0, h):
    gx = (g(x0 + h, y0) - g(x0 - h, y0)) / (2 * h)
    gy = (g(x0, y0 + h) - g(x0, y0 - h)) / (2 * h)
    return gx, gy
```

This provides an approximation that can be compared to the exact derivatives from SymPy.

---

### 3. Accuracy Comparison

This function compares **exact derivatives** (computed symbolically using SymPy) with **numerical derivatives** (computed using the finite difference method) for different step sizes `h`.

It measures **how accurate** the finite difference method is and visualizes the results using a **log–log error plot**.

```python
def derivative_accuracy():
    x0 = 1.0
    y0 = 1.0
```

Sets the point at which derivatives are tested.
Here, the derivatives will be computed at ( x = 1.0 ) for the 1D function ( f(x) ),
and at ( (x, y) = (1.0, 1.0) ) for the 2D surface ( g(x, y) ).


```python
h_values = np.logspace(-1, -8, 8)
```

Creates a list of step sizes `h` on a **logarithmic scale** between ( 10^(-1) ) and ( 10^(-8) ).
This allows you to test the accuracy of the finite difference method at different levels of precision.

So h_values looks like:

```
[1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
```

```python
errors_f = []
errors_gx = []
errors_gy = []
```

These empty lists will store the absolute error values for:

* `errors_f` → derivative of `f(x)`
* `errors_gx` → partial derivative of `g(x, y)` with respect to `x`
* `errors_gy` → partial derivative of `g(x, y)` with respect to `y`



```python
exact_fx = f_prime(x0)
exact_gx = g_x(x0, y0)
exact_gy = g_y(x0, y0)
```

Computes the exact derivative values at the test point.
These serve as the “ground truth” for comparing the finite difference approximations. Then in main loop:

```python
for h in h_values:
    approx_fx = finite_diff_1D(f, x0, h)
    approx_gx, approx_gy = finite_diff_2D(g, x0, y0, h)
```

For each `h` value:

* `finite_diff_1D()` approximates ( f '(x_0) )
* `finite_diff_2D()` approximates ( g_x(x_0, y_0) ) and ( g_y(x_0, y_0) )

This simulates how numerical derivatives behave when the step size changes.


```python
errors_f.append(abs(approx_fx - exact_fx))
errors_gx.append(abs(approx_gx - exact_gx))
errors_gy.append(abs(approx_gy - exact_gy))
```

For each `h`, the code computes the **absolute difference** between:

* the numerical approximation, and
* the exact symbolic derivative

Then it stores the error in the corresponding list.
These errors will later show how accuracy improves or worsens as h changes.
Then we are creating a Results Table


```python
df = pd.DataFrame({
    'h': h_values,
    'Error f\'(x)': errors_f,
    'Error g_x': errors_gx,
    'Error g_y': errors_gy
})
print(df.to_string(index=False))
```

Creates a Pandas DataFrame that neatly organizes all results and prints them as a formatted table.


---

### **Plotting the Error Behavior**

```python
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
```
Uses **log–log scaling** (`plt.loglog`) so you we see changes across several orders of magnitude. Each line shows how the error changes with `h`:

  * Blue line → 1D derivative
  * Orange/Green → partial derivatives for 2D
* The expected shape is a **U-shaped curve**:

  1) Error decreases as `h` gets smaller (better approximation)
  2) Then increases again for very tiny `h` due to **floating-point rounding errors**



The function displays
A **numerical table** of absolute errors and **plot** showing error vs. step size (on a log scale)


---

### 4. Tangent Line Visualization



This function visualizes a **1D function** and its **tangent line** at a specific point.
It helps demonstrate what a derivative represents, the **slope of the function** at a single point, by drawing both the curve and the tangent line on the same plot.



```python
x0 = 1.0
y0 = f(x0)
slope = f_prime(x0)
```

* `x0` — the point where the tangent will touch the curve.
* `y0 = f(x0)` — computes the function value (the y-coordinate).
* `slope = f_prime(x0)` — uses the derivative function to find the slope of the tangent at `x0`.

So, at `x = 1`, the program knows exactly **where** the tangent touches the curve and **how steep** it is.



```python
X = np.linspace(-3, 3, 200)
```

Creates a range of `x` values for plotting the curve.
It generates 200 evenly spaced points between -3 and 3, giving a smooth line.



```python
plt.figure(figsize=(7, 5))
plt.plot(X, f(X), label='f(x) = x² + 2x')
```

Starts a new plot and draws the main function ( f(x) = x^2 + 2x ).
This will appear as a **parabola** on the graph.



```python
plt.plot(X, y0 + slope*(X - x0), '--', label='tangent line')
```

Draws the **tangent line**.
It uses the point-slope equation of a line:
$$
\
y = f(x_0) + f'(x_0)(x - x_0)
\
$$
* `y0` → where the line touches the curve
* `slope` → how steep the line is
* The line is plotted in a dashed style (`'--'`) to distinguish it from the main curve.

---

```python
plt.scatter([x0], [y0], color='red')
```

Marks the exact contact point between the function and the tangent line in red.
This shows visually that both share the same slope and touch at that one spot.



```python
plt.xlabel('x')
plt.ylabel('y')
plt.title('Tangent Line at x₀ = 1')
plt.legend()
plt.grid(True)
plt.show()
```

Adds labels, title, legend, and grid lines to make the plot clear and well formatted.
`plt.show()` finally displays the graph.


The output window shows:

* The **parabola** ( f(x) = x^2 + 2x ) (blue curve)
* The **tangent line** at ( x = 1 ) (orange dashed line)
* A **red point** marking where the tangent touches the curve


---

### 5. Tangent Plane Visualization

This function visualizes both the **3D surface** of a two-variable function ( g(x, y) ) and its **tangent plane** at a specific point.
It helps illustrate how partial derivatives ( g_x ) and ( g_y ) determine the **slope** of the surface in the x and y directions.




```python
x0, y0 = 1.0, 1.0
z0 = g(x0, y0)
gx_val = g_x(x0, y0)
gy_val = g_y(x0, y0)
```

* `(x0, y0)` — coordinates of the point where the tangent plane touches the surface.
* `z0` — the function value at that point, i.e. the **height** on the surface.
* `gx_val` and `gy_val` — partial derivatives of ( g(x, y) ) with respect to x and y.
  These represent how steep the surface is in each direction.

For ( g(x, y) = x^2 + y^2 ),
the partial derivatives are:
[
g_x = 2x, \quad g_y = 2y
]
so at (1, 1), both slopes are equal to 2.



```python
X = np.linspace(-2, 2, 40)
Y = np.linspace(-2, 2, 40)
X, Y = np.meshgrid(X, Y)
Z = g(X, Y)
```

* Generates a 2D grid of X and Y coordinates.
* `np.meshgrid` creates matrices representing all combinations of x and y — this is required for 3D plotting.
* `Z = g(X, Y)` computes the surface height for each grid point.

The result is three 2D arrays (X, Y, Z) representing the full 3D surface.



```python
Z_tangent = z0 + gx_val*(X - x0) + gy_val*(Y - y0)
```

Creates the **tangent plane** equation.
It uses the point-slope form for surfaces:
[
z = g(x_0, y_0) + g_x(x_0, y_0)(x - x_0) + g_y(x_0, y_0)(y - y_0)
]

This gives a flat orange plane that touches the curved surface exactly at `(x0, y0, z0)`.


```python
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
```

Sets up a 3D figure using Matplotlib’s `Axes3D` interface.



```python
ax.plot_surface(X, Y, Z, alpha=0.6, cmap='viridis')
ax.plot_surface(X, Y, Z_tangent, alpha=0.5, color='orange')
```

* The first surface (`Z`) — the actual function ( g(x, y) ), plotted with a colormap (`viridis`) and 60% opacity.
* The second surface (`Z_tangent`) — the tangent plane, shown in **orange** and slightly transparent.

This makes it easy to see where the two surfaces meet.



```python
ax.scatter(x0, y0, z0, color='red', s=50)
```

Adds a **red point** marking the exact location where the tangent plane touches the surface.
This point is common to both the surface and the plane.



```python
ax.set_title('Tangent Plane to g(x,y) = x² + y² at (1,1)')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
plt.show()
```

Adds labels, a title, and displays the final 3D plot.
The graph will show:

* Green curved bowl (the surface)
* Orange flat plane (the tangent)
* Red dot (the touching point)




When you run this function, we’ll see:

* A 3D **paraboloid surface** ( g(x, y) = x^2 + y^2 )
* A **tangent plane** touching it at the point (1, 1)
* A clear color contrast and transparency, helping you see where the plane and surface align perfectly

###  6. Run All Functions

Finally, most satisfying of all, we call each function to execute the full demonstration:

```python
if __name__ == "__main__":
    derivative_accuracy()
    plot_tangent_line()
    plot_tangent_plane()

```
