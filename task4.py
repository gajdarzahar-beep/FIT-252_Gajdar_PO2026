import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

A, B = 1, 6


def f(x):
    return np.log(np.sqrt(x))



class Task4:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.x = np.linspace(A, B, 200)
        self.y = f(self.x)

        self.uniform_sample = self.rng.integers(0, 100, size=100)
        self.normal_sample = np.clip(
            self.rng.normal(loc=50, scale=15, size=100).astype(int), 0, 99)
        self.dice_sample = self.rng.integers(1, 5, size=50)

        x1 = np.linspace(0, 10, 50)
        x2 = np.linspace(0, 10, 50)
        self.X1, self.X2 = np.meshgrid(x1, x2)
        self.Z = (self.X1 - 3) ** 2 + (self.X2 - 1) ** 2

    def point1_prepare(self):
        print("Пункт 1. Подготовка точек и значений функции")
        print(f"Отрезок: [{A}, {B}], точек: {len(self.x)}")
        print(f"Первые 5 значений x: {self.x[:5]}")
        print(f"Первые 5 значений y: {self.y[:5]}")

    def point2_simple_plot(self):
        print("Пункт 2. Простой график")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(self.x, self.y, label="y = ln(sqrt(x))", color="tab:blue")
        ax.set_title("График функции y = ln(sqrt(x))", fontsize=16)
        ax.set_xlabel("x", fontsize=12)
        ax.set_ylabel("y", fontsize=12)
        ax.legend()
        fig.tight_layout()
        plt.show()

    def point3_scatter(self):
        print("Пункт 3. Точечный график")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(self.x, self.y, marker="o", color=(0.8, 0.2, 0.2),
                   label="точки")
        ax.set_title("Точечный график функции", fontsize=16)
        ax.set_xlabel("x", fontsize=12)
        ax.set_ylabel("y", fontsize=12)
        ax.grid(True, color="gray", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        plt.show()

    def point4_histograms(self):
        print("Пункт 4. Две гистограммы")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(self.uniform_sample, bins=15, color="tab:orange",
                alpha=0.7, label="Равномерное")
        ax.hist(self.normal_sample, bins=25, color="tab:green",
                alpha=0.7, label="Нормальное")
        ax.set_title("Сравнение распределений", fontsize=16)
        ax.set_xlabel("Значение", fontsize=12)
        ax.set_ylabel("Частота", fontsize=12)
        ax.legend()
        fig.tight_layout()
        plt.show()

    def point5_dice_charts(self):
        print("Пункт 5. Круговая и столбчатая диаграммы")
        values, counts = np.unique(self.dice_sample, return_counts=True)
        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A"]

        fig1, ax1 = plt.subplots(figsize=(6, 6))
        ax1.pie(counts, labels=values, autopct="%1.1f%%",
                colors=colors, startangle=90)
        ax1.set_title("Круговая диаграмма (выборка 1..4)", fontsize=14)
        fig1.tight_layout()
        plt.show()

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.bar(values, counts, color=colors)
        ax2.set_title("Столбчатая диаграмма (выборка 1..4)", fontsize=14)
        ax2.set_xlabel("Значение")
        ax2.set_ylabel("Частота")
        ax2.set_xticks(values)
        fig2.tight_layout()
        plt.show()

    def point6_3d(self):
        print("Пункт 6. Трёхмерный график")
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(self.X1, self.X2, self.Z, cmap="viridis", alpha=0.8)
        ax.set_title("3D-график f(x1,x2) = (x1-3)^2 + (x2-1)^2", fontsize=12)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_zlabel("f")
        fig.tight_layout()
        plt.show()

    def point7_subplots(self):
        print("Пункт 7. Сетка 2x2 из 4 графиков")
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle("Сводная сетка графиков", fontsize=20)

        ax1 = axes[0, 0]
        ax1.plot(self.x, self.y, color="tab:blue")
        ax1.set_title("Простой график", fontsize=12)
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")

        ax2 = axes[0, 1]
        ax2.scatter(self.x, self.y, marker="o", color=(0.8, 0.2, 0.2))
        ax2.set_title("Точечный график", fontsize=12)
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.grid(True, color="gray", alpha=0.4)

        ax3 = axes[1, 0]
        values, counts = np.unique(self.dice_sample, return_counts=True)
        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A"]
        ax3.pie(counts, labels=values, autopct="%1.1f%%",
                colors=colors, startangle=90)
        ax3.set_title("Круговая диаграмма", fontsize=12)

        ax4 = fig.add_subplot(2, 2, 4, projection="3d")
        ax4.plot_surface(self.X1, self.X2, self.Z, cmap="viridis", alpha=0.8)
        ax4.set_title("3D-график", fontsize=12)
        ax4.set_xlabel("x1")
        ax4.set_ylabel("x2")
        ax4.set_zlabel("f")

        ax1.set_facecolor("#f0f8ff")

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()

    def point8_styles(self):
        print("Пункт 8. Демонстрация 3 стилей")
        available = plt.style.available
        chosen = [s for s in ["ggplot", "seaborn-v0_8", "classic"]
                  if s in available]
        if len(chosen) < 3:
            chosen = available[:3]
        print(f"Выбранные стили: {chosen}")

        for style in chosen:
            plt.style.use(style)
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
            fig.suptitle(f"Стиль: {style}", fontsize=20)

            axes[0, 0].plot(self.x, self.y)
            axes[0, 0].set_title("Простой график")

            axes[0, 1].scatter(self.x, self.y)
            axes[0, 1].set_title("Точечный график")

            values, counts = np.unique(self.dice_sample, return_counts=True)
            axes[1, 0].pie(counts, labels=values, autopct="%1.1f%%")
            axes[1, 0].set_title("Круговая")

            ax4 = fig.add_subplot(2, 2, 4, projection="3d")
            ax4.plot_surface(self.X1, self.X2, self.Z, cmap="viridis", alpha=0.8)
            ax4.set_title("3D")

            fig.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show()

        plt.style.use("default")

    def run(self):
        self.point1_prepare()
        self.point2_simple_plot()
        self.point3_scatter()
        self.point4_histograms()
        self.point5_dice_charts()
        self.point6_3d()
        self.point7_subplots()
        self.point8_styles()


if __name__ == "__main__":
    Task4().run()