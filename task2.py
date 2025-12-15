import os
import matplotlib.pyplot as plt
import numpy as np
from math import sin, radians, pi
import scipy.integrate as spi
from collections.abc import Iterable
import random


# Визначення функції та межі інтегрування
def f(x):
    return [sin(radians(i)) for i in x] if isinstance(x, Iterable) else abs(sin(radians(x)))


# Перевіряєм, чи знаходиться точка (x, y) всередині графіка.
def is_inside(x, y):
    return (y >= 0 and y <= sin(radians(x))) or (y < 0 and y >= sin(radians(x)))


def run_experiment(a, b, num_points, exp_id=1, plot_dir="plots"):
    # Generate random points
    xb = []
    yb = []
    xr = []
    yr = []
    for point in ((random.uniform(a, b), random.uniform(-1, 1)) for _ in range(num_points)):
        if is_inside(point[0], point[1]):
            xb.append(point[0])
            yb.append(point[1])
        else:
            xr.append(point[0])
            yr.append(point[1])

    # Counts
    M = len(xb)     # inside
    N = len(xr) + M # total

    # Monte Carlo area
    Sm = M / N * (b - a) * 2

    # Reference area by SciPy
    S, _ = spi.quad(f, a, b)

    # Створення діапазону значень для x
    x = np.linspace(-90, 480, 600)
    y = f(x)

    # Створення графіка
    fig, ax = plt.subplots()

    ax.scatter(xb, yb, s=10, color=['blue'])
    ax.scatter(xr, yr, s=10, color=['red'])

    # Створення графіка
    ax.plot(x, y, 'r', linewidth=2)

    # Заповнення області під кривою
    ix = np.linspace(a, b)
    iy = f(ix)
    ax.fill_between(ix, iy, color='gray', alpha=0.3)

    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')

    ax.axvline(x=a, color='gray', linestyle='--')
    ax.axvline(x=b, color='gray', linestyle='--')
    ax.set_title(f"""
        #{exp_id}: Графік інтегрування f(x) = sin(x) від {a} до {b}
        Перевірка: {S:.4f}, Монте-Карло: {Sm:.4f} (всередині: {M}, загальна: {N})
    """)
    plt.grid()

    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, f"exp_{exp_id}_a{a}_b{b}_n{num_points}.png")
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"#{exp_id}: [{a}, {b}], N={num_points}, Sm={Sm:.6f}, S={S:.6f}, |Sm−S|={abs(Sm - S):.6f} -> plot: {plot_path}")

    return {
        "exp_id": exp_id,
        "a": a,
        "b": b,
        "num_points": num_points,
        "M_inside": M,
        "N_total": N,
        "Sm_monte_carlo": Sm,
        "S_scipy": S,
        "abs_error": abs(Sm - S),
        "rel_error_pct": (abs(Sm - S) / (abs(S) if S != 0 else 1.0)) * 100.0,
        "plot_path": plot_path,
    }


def write_summary_markdown(results, output_path="experiment_summary.md"):
    # Markdown table (English to avoid encoding issues)
    lines = []
    lines.append("# Підсумок експериментів підрахунку площі sin(x)\n")
    lines.append("## Результати\n")
    lines.append("| # | [a, b] (град) | N точок | M всередині | Монте Карло Sm | Перевірка S | Sm−S | Відносна різниця % | Малюнок |")
    lines.append("|---:|:------------:|---------:|---------:|---------------:|--------:|------:|------------------:|:-----|")

    best = min(results, key=lambda r: r["abs_error"])
    worst = max(results, key=lambda r: r["abs_error"])

    for r in results:
        lines.append(
            f"| {r['exp_id']} "
            f"| [{r['a']}, {r['b']}] "
            f"| {r['num_points']} "
            f"| {r['M_inside']} "
            f"| {r['Sm_monte_carlo']:.6f} "
            f"| {r['S_scipy']:.6f} "
            f"| {r['abs_error']:.6f} "
            f"| {r['rel_error_pct']:.4f} "
            f"| [{os.path.basename(r['plot_path'])}](./plots/{os.path.basename(r['plot_path'])}) |"
        )

    lines.append("\n## Інсайти")
    lines.append("- Зі збільшенням кількості точок N оцінка методом Монте-Карло зазвичай покращується; похибка масштабується приблизно як O(1/√N).")
    lines.append(f"- Найменша абсолютна похибка: експеримент №{best['exp_id']} на відрізку [{best['a']}, {best['b']}] з N={best['num_points']}: |Sm−S|={best['abs_error']:.6f} (відносна {best['rel_error_pct']:.4f}%).")
    lines.append(f"- Найбільша абсолютна похибка: експеримент №{worst['exp_id']} на відрізку [{worst['a']}, {worst['b']}] з N={worst['num_points']}: |Sm−S|={worst['abs_error']:.6f} (відносна {worst['rel_error_pct']:.4f}%).")
    lines.append("- Ширші інтервали інтегрування дають більші площі; щоб зберігати точність на ширших інтервалах, варто збільшувати N.")
    lines.append("- Випадковість методу Монте-Карло викликає флуктуації; результати відтворювані за однакової поведінки генератора випадкових чисел random у Python.")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    # Define a minimal set of experiments (includes original interval)
    experiments = [
        {"a": 20, "b": 85, "num_points": 15000},
        {"a": 10, "b": 60, "num_points": 8000},
        {"a": 30, "b": 120, "num_points": 12000},
        {"a": 45, "b": 195, "num_points": 15000},
        {"a": 60, "b": 250, "num_points": 20000},
        {"a": 99, "b": 350, "num_points": 30000},
    ]

    plot_dir = "plots"
    os.makedirs(plot_dir, exist_ok=True)

    results = []
    for i, cfg in enumerate(experiments, start=1):
        res = run_experiment(cfg["a"], cfg["b"], cfg["num_points"], exp_id=i, plot_dir=plot_dir)
        results.append(res)

    write_summary_markdown(results, output_path="summary.md")
    print("Saved summary markdown: summary.md")
    print(f"Saved {len(results)} plots to: {plot_dir}")


if __name__ == "__main__":
    main()
