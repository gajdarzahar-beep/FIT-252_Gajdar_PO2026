import numpy as np
from scipy import stats


def print_matrix(mat, name="Матрица"):
    print(f"{name}:")
    for row in mat:
        print("  " + " ".join(f"{x:10.4f}" for x in row))


class Task3:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        # Матрица коэффициентов из п.1.10, вариант 2
        self.M = np.array([
            [2.0, -5.0, 1.0, 0.0],
            [1.0, -1.0, -13.0, 0.0],
            [3.0, -2.0, -2.0, -4.0],
            [4.0, 0.0, 2.7, -1.3],
        ], dtype=float)

    def point1_take_matrix(self):
        print("Пункт 1. Матрица из п.1.10 (вариант 2)")
        print_matrix(self.M, "M")

    def point2_lup(self):
        print("Пункт 2. LUP-разложение")
        A = self.M.copy()
        n = A.shape[0]
        L = np.eye(n)
        U = A.copy()
        P = np.eye(n)

        for i in range(n):
            pivot = np.argmax(np.abs(U[i:, i])) + i
            if pivot != i:
                U[[i, pivot]] = U[[pivot, i]]
                P[[i, pivot]] = P[[pivot, i]]
                L[[i, pivot], :i] = L[[pivot, i], :i]
            for j in range(i + 1, n):
                factor = U[j, i] / U[i, i]
                L[j, i] = factor
                U[j, i:] -= factor * U[i, i:]

        self.L, self.U, self.P = L, U, P
        print_matrix(L, "L")
        print_matrix(U, "U")
        print_matrix(P, "P")
        err = np.max(np.abs(P @ self.M - L @ U))
        print(f"Проверка P·M = L·U: макс. разница = {err:.3e}")

    def point3_determinant(self):
        print("Пункт 3. Определитель")
        det_L = np.prod(np.diag(self.L))
        det_U = np.prod(np.diag(self.U))
        det_P = np.linalg.det(self.P)
        det_M = det_L * det_U / det_P
        print(f"det(L) = {det_L:.6f}")
        print(f"det(U) = {det_U:.6f}")
        print(f"det(P) = {det_P:.6f}")
        print(f"det(M) = det(L)·det(U)/det(P) = {det_M:.6f}")
        print(f"Сверка np.linalg.det(M)       = {np.linalg.det(self.M):.6f}")

    def point4_samples(self):
        print("Пункт 4. Генерация выборок")
        self.uniform_sample = self.rng.integers(0, 100, size=100)
        self.normal_sample = np.clip(self.rng.normal(loc=50, scale=15, size=100).astype(int), 0, 99)
        print("Равномерная (первые 10):", self.uniform_sample[:10])
        print("Нормальная  (первые 10):", self.normal_sample[:10])

    def point5_stats(self):
        print("Пункт 5. Статистики выборок")
        for name, sample in (("Равномерная", self.uniform_sample),
                             ("Нормальная", self.normal_sample)):
            print(name})
            print(f"Среднее:           {np.mean(sample):.6f}")
            print(f"Мода:              {stats.mode(sample, keepdims=False).mode}")
            print(f"Медиана:           {np.median(sample):.6f}")
            print(f"Минимум:           {np.min(sample)}")
            print(f"Максимум:          {np.max(sample)}")
            print(f"Стандартное откл.: {np.std(sample, ddof=1):.6f}")

    def point6_chisquare(self):
        print("Пункт 6. Хи-квадрат (p-value)")
        for name, sample in (("Равномерная", self.uniform_sample),
                             ("Нормальная", self.normal_sample)):
            bins = np.linspace(sample.min(), sample.max() + 1, 11)
            observed, _ = np.histogram(sample, bins=bins)
            expected = np.full_like(observed, observed.sum() / len(observed),
                                    dtype=float)
            chi2, p = stats.chisquare(observed, expected)
            print(name)
            print(f"Наблюдаемые частоты: {observed}")
            print(f"Ожидаемые частоты:   {expected}")
            print(f"chi2 = {chi2:.6f}, p-value = {p:.6f}")
            if p < 0.05:
                print("p < 0.05: нулевая гипотеза (не равномерное) отвергается")
            else:
                print("p >= 0.05: нет оснований отвергнуть нулевую гипотезу")

    def run(self):
        self.point1_take_matrix()
        self.point2_lup()
        self.point3_determinant()
        self.point4_samples()
        self.point5_stats()
        self.point6_chisquare()

if __name__ == "__main__":
    Task3().run()