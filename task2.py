import numpy as np
import sympy as sp
from scipy import integrate
from scipy.optimize import minimize

X0 = 2
A, B = 1, 6


def get_expr():
    x = sp.Symbol("x")
    return sp.log(sp.sqrt(x))


def f_np(x):
    return np.log(np.sqrt(x))


def point1_derivatives():
    print("Пункт 1. Первая и вторая производные (sympy)")
    x = sp.Symbol("x")
    expr = get_expr()

    d1 = sp.diff(expr, x)
    d2 = sp.diff(d1, x)

    print(f"Функция: y = {expr}")
    print(f"Первая производная:  y'  = {d1}")
    print(f"Вторая производная:  y'' = {d2}")
    print(f"x0 = {X0}")
    print(f"y'({X0})  = {float(d1.subs(x, X0)):.6f}")
    print(f"y''({X0}) = {float(d2.subs(x, X0)):.6f}")


def point2_symbolic_derivative():
    print("Пункт 2. Символьное представление производной (sympy)")
    x = sp.Symbol("x")
    expr = get_expr()
    d1 = sp.diff(expr, x)
    print(f"Производная: {d1}")
    print(f"Упрощённо:   {sp.simplify(d1)}")


def point3_definite_integral(n: int = 10000):
    print("Пункт 3. Определённый интеграл (метод прямоугольников, scipy)")
    h = (B - A) / n
    x_mid = np.linspace(A + h / 2, B - h / 2, n)
    rect_val = h * np.sum(f_np(x_mid))

    quad_val, _ = integrate.quad(f_np, A, B)

    print(f"Отрезок: [{A}, {B}], n = {n}")
    print(f"Интеграл (прямоугольники) = {rect_val:.6f}")
    print(f"Интеграл (quad, сверка)   = {quad_val:.6f}")
    print(f"Разница: {abs(rect_val - quad_val):.3e}")


def point4_indefinite_integral():
    print("Пункт 4. Неопределённый интеграл (sympy)")
    x = sp.Symbol("x")
    expr = get_expr()
    integral = sp.integrate(expr, x)
    print(f"∫ y dx = {integral} + C")


def point5_optimization():
    print("Пункт 5. Нелинейная оптимизация")
    objective = lambda x: (x[0] - 3) ** 2 + (x[1] - 1) ** 2
    constraints = [
        {"type": "ineq", "fun": lambda x: -2 * x[0] + x[1] - 2},
        {"type": "ineq", "fun": lambda x: 3 * x[1] - 10},
    ]
    bounds = [(0, None), (0, None)]
    x0 = np.array([1.0, 4.0])

    res = minimize(objective, x0, method="SLSQP",
                   bounds=bounds, constraints=constraints)
    print(f"Успех: {res.success}")
    print(f"Оптимальное решение x = {res.x}")
    print(f"Оптимальное значение f = {res.fun:.6f}")
    print(f"Сообщение: {res.message}")


def run():
    point1_derivatives()
    point2_symbolic_derivative()
    point3_definite_integral()
    point4_indefinite_integral()
    point5_optimization()


if __name__ == "__main__":
    run()