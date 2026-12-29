import numpy as np
import os


class MatrixLab:

    def __init__(self):
        self.my_array = None
        self.A = None
        self.B = None
        self.A_pow = None
        self.B_pow = None
        self.seed = 42
        self.rng = np.random.default_rng(self.seed)

    def print_matrix(self, mat, name="Матрица"):
        print(f"{name}:")
        if mat.ndim == 1:
            print("  " + " ".join(
                f"{x:10.2f}" if isinstance(x, (float, np.floating)) else f"{x:6d}"
                for x in mat
            ))
        else:
            for row in mat:
                print("  " + " ".join(
                    f"{x:10.2f}" if isinstance(x, (float, np.floating)) else f"{x:6d}"
                    for x in row
                ))

    def create_array(self):
        print("ПУНКТ 1. Создание массива")
        self.my_array = np.arange(10, 70, 2)
        self.print_matrix(self.my_array, "Одномерный массив my_array")
        print()

    def form_matrix_A(self):
        print("ПУНКТ 2. Формирование матрицы A")
        matrix_6x5 = self.my_array.reshape(6, 5)
        self.print_matrix(matrix_6x5, "Матрица 6x5 до транспонирования")
        self.A = matrix_6x5.T
        print()
        self.print_matrix(self.A, "Транспонированная матрица A")
        print(f"Размер матрицы A: {self.A.shape}")
        print()

    def transform_A(self):
        print("ПУНКТ 3. Преобразование элементов A")
        # Одна строка кода: умножение на 2.5 и вычитание 5
        self.A = self.A * 2.5 - 5
        self.print_matrix(self.A, "Преобразованная матрица A (A * 2.5 - 5)")
        print(f"Минимальный элемент матрицы A: {self.A.min()}")
        print()

    def create_matrix_B(self):
        print("ПУНКТ 4. Создание матрицы B")
        # Генератор с фиксированным seed для воспроизводимости
        self.B = self.rng.integers(0, 10, size=(6, 3))
        self.print_matrix(self.B, "Матрица B (6x3), случайные числа из [0, 10)")
        print(f"Размерность матрицы B: {self.B.shape}")
        print()

    def sum_vectors(self):
        print("ПУНКТ 5. Векторы сумм")
        a = self.A.sum(axis=1)
        b = self.B.sum(axis=0)
        self.print_matrix(a, f"Вектор a (суммы по строкам A), размер {a.shape}")
        print()
        self.print_matrix(b, f"Вектор b (суммы по столбцам B), размер {b.shape}")
        print()

    def multiply_matrices(self):
        print("ПУНКТ 6. Умножение матриц A · B")
        result = self.A @ self.B
        self.print_matrix(result, "Результат A · B")
        print(f"Размерность результата: {result.shape}")
        print()

    def make_square(self):
        print("ПУНКТ 7. Приведение к квадратному виду")
        self.A = np.delete(self.A, 2, axis=1)
        self.print_matrix(self.A, "Матрица A после удаления третьего столбца")
        print(f"Размер A: {self.A.shape}")

        new_cols = self.rng.integers(10, 20, size=(6, 3))
        self.B = np.hstack([self.B, new_cols])
        print()
        self.print_matrix(self.B, "Матрица B после добавления трёх столбцов")
        print(f"Размер B: {self.B.shape}")
        print()

    def determinants_and_inverses(self):
        print("ПУНКТ 8. Определители и обратные матрицы")
        det_A = np.linalg.det(self.A)
        det_B = np.linalg.det(self.B)
        print(f"Определитель A: {det_A:.6f}")
        print(f"Определитель B: {det_B:.6f}")

        for name, mat in (("A", self.A), ("B", self.B)):
            try:
                inv = np.linalg.inv(mat)
                print()
                self.print_matrix(inv, f"Обратная матрица {name}")
            except np.linalg.LinAlgError:
                print(f"\nМатрица {name} вырождена — обратная матрица не существует.")
        print()

    def matrix_powers(self):
        print("ПУНКТ 9. Возведение в степень")
        self.A_pow = np.linalg.matrix_power(self.A, 6)
        self.B_pow = np.linalg.matrix_power(self.B, 14)
        self.print_matrix(self.A_pow, "Матрица A^6")
        print()
        self.print_matrix(self.B_pow, "Матрица B^14")
        print()

    def solve_system(self):
        print("ПУНКТ 10. Решение системы уравнений (вариант 2)")
        coeff = np.array([
            [2.0, -5.0, 1.0, 0.0],
            [1.0, -1.0, -13.0, 0.0],
            [3.0, -2.0, -2.0, -4.0],
            [4.0, 0.0, 2.7, -1.3]
        ], dtype=float)
        rhs = np.array([-4.0, 2.6, 1.0, -2.0], dtype=float)

        self.print_matrix(coeff, "Матрица коэффициентов")
        print()
        self.print_matrix(rhs, "Вектор правых частей")

        try:
            solution = np.linalg.solve(coeff, rhs)
            print()
            self.print_matrix(solution, "Решение системы (x1, x2, x3, x4)")

            residual = coeff @ solution - rhs
            print()
            self.print_matrix(residual, "Вектор невязки")
            norm = np.linalg.norm(residual)
            print(f"Норма невязки: {norm:.2e}")
            if norm < 1e-9:
                print("Невязка близка к нулю — решение корректно.")
            else:
                print("Невязка не близка к нулю!")
        except np.linalg.LinAlgError:
            print("\nСистема не имеет единственного решения (вырожденная матрица).")
        print()

    def additional_analysis(self):
        print("ПУНКТ 11. Дополнительный анализ матриц A и B (после п.9)")

        for name, mat in (("A^6", self.A_pow), ("B^14", self.B_pow)):
            print(f"\nМатрица {name}:")
            print(f"  Ранг: {np.linalg.matrix_rank(mat)}")
            print(f"  Среднее значение элементов: {mat.mean():.6f}")
            cov = np.cov(mat)
            self.print_matrix(cov, "  Ковариационная матрица")

        idx = np.unravel_index(np.argmax(self.A_pow), self.A_pow.shape)
        print(f"\nИндексы максимального элемента в A^6: "
              f"строка={idx[0]}, столбец={idx[1]}")
        print(f"Максимальный элемент: {self.A_pow[idx]}")

        B_flat = self.B_pow.flatten()
        print(f"\nB^14 как одномерный вектор, размер: {B_flat.shape}")
        self.print_matrix(B_flat, "Элементы B^14")
        print()

    def save_and_load(self):
        print("ПУНКТ 12. Сохранение и загрузка матриц")
        files = {"A": "matrix_A.csv", "B": "matrix_B.csv"}

        for name, mat in (("A", self.A_pow), ("B", self.B_pow)):
            np.savetxt(files[name], mat, delimiter=",")
            print(f"Матрица {name} сохранена в {files[name]}")
        print()

        for name, mat in (("A", self.A_pow), ("B", self.B_pow)):
            loaded = np.loadtxt(files[name], delimiter=",")
            diff = np.max(np.abs(mat - loaded))
            print(f"Матрица {name}: максимальная абсолютная разница = {diff:.2e}")
            if diff < 1e-12:
                print("  Разница близка к нулю — загрузка корректна.")
            print()

        for f in files.values():
            if os.path.exists(f):
                os.remove(f)

    def run(self):
        self.create_array()
        self.form_matrix_A()
        self.transform_A()
        self.create_matrix_B()
        self.sum_vectors()
        self.multiply_matrices()
        self.make_square()
        self.determinants_and_inverses()
        self.matrix_powers()
        self.solve_system()
        self.additional_analysis()
        self.save_and_load()

if __name__ == "__main__":
    lab = MatrixLab()
    lab.run()