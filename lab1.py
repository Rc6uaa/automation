import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# ПРАКТИЧЕСКАЯ РАБОТА №1
# Получение приближенной математической модели объекта
# управления графоаналитическим методом
#
# Вариант 4
# ============================================================


# ============================================================
# 1. ИСХОДНЫЕ ДАННЫЕ ВАРИАНТА 4
# ============================================================

# Из таблицы 4 методического пособия
Y_scale_coef = 35       # масштабный коэффициент Y
t_scale_coef = 60       # масштабный коэффициент времени
delta_X = 8             # входной сигнал, % х.р.о.


# ============================================================
# 2. ДАННЫЕ, СНЯТЫЕ С ГРАФИКА (рис. 39)
# ============================================================

# Установившееся значение в делениях графика
Y_graph_max = 9.9

# Запаздывание в делениях графика
tau_graph = 0.40

# Время достижения 63% Yуст
t063_graph = 2.10


# ============================================================
# 3. РАСЧЕТ ПАРАМЕТРОВ
# ============================================================

# Установившееся значение в реальном масштабе
Y_max = Y_graph_max * Y_scale_coef

# Коэффициент усиления
k = Y_max / delta_X

# Запаздывание в реальном масштабе
tau = tau_graph * t_scale_coef

# Постоянная времени в делениях графика
T_graph = t063_graph - tau_graph

# Постоянная времени в реальном масштабе
T = T_graph * t_scale_coef


print("\n" + "=" * 60)
print("ПРАКТИЧЕСКАЯ РАБОТА №1")
print("ВАРИАНТ 4")
print("=" * 60)

print("\nИСХОДНЫЕ ДАННЫЕ:")
print(f"Масштаб Y       = {Y_scale_coef}")
print(f"Масштаб времени = {t_scale_coef} с")
print(f"ΔX               = {delta_X} % х.р.о.")


print("\nРАСЧЕТ ПАРАМЕТРОВ:")

print(
    f"Ymax = {Y_graph_max} * {Y_scale_coef}"
    f" = {Y_max:.3f}"
)

print(
    f"k = {Y_max:.3f} / {delta_X}"
    f" = {k:.5f}"
)

print(
    f"tau = {tau_graph} * {t_scale_coef}"
    f" = {tau:.3f} с"
)

print(
    f"T = ({t063_graph} - {tau_graph})"
    f" * {t_scale_coef}"
    f" = {T:.3f} с"
)


print("\nПЕРЕДАТОЧНАЯ ФУНКЦИЯ:")

print(
    f"W(s) = {k:.5f} / "
    f"({T:.3f}s + 1) * exp(-{tau:.3f}s)"
)


# ============================================================
# 4. МАТЕМАТИЧЕСКАЯ МОДЕЛЬ
# ============================================================

def model(t):
    """
    Реакция объекта первого порядка с чистым запаздыванием
    на ступенчатое воздействие delta_X.
    """

    t = np.asarray(t, dtype=float)

    y = np.zeros_like(t)

    mask = t >= tau

    y[mask] = Y_max * (
        1 - np.exp(-(t[mask] - tau) / T)
    )

    return y


# ============================================================
# 5. ПЛАВНАЯ РАСЧЕТНАЯ КРИВАЯ
# ============================================================

t_model = np.linspace(0, 600, 2000)

Y_model = model(t_model)


# ============================================================
# 6. ГРАФИК РАСЧЕТНОЙ КРИВОЙ
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    t_model,
    Y_model,
    color="green",
    linewidth=2,
    label="Расчетная модель"
)

plt.axhline(
    Y_max,
    color="gray",
    linestyle="--",
    label=f"Yуст = {Y_max:.1f}"
)

plt.axvline(
    tau,
    color="red",
    linestyle="--",
    label=f"τ = {tau:.0f} с"
)

plt.xlabel("t, с")
plt.ylabel("Y(t)")

plt.title(
    "Расчетная кривая разгона\n"
    "Вариант 4"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "01_model_variant_4.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 7. ЭКСПЕРИМЕНТАЛЬНЫЕ ДАННЫЕ
# ============================================================

# X — время в делениях исходного графика
X = np.arange(0, 10.5, 0.5)


# Y — приближенные значения кривой №4 с рисунка 39
Y = np.array([
    0.00,
    0.40,
    2.80,
    4.60,
    5.90,
    6.90,
    7.70,
    8.30,
    8.70,
    9.00,
    9.20,
    9.40,
    9.50,
    9.60,
    9.70,
    9.75,
    9.80,
    9.82,
    9.84,
    9.85,
    9.87
])


# ============================================================
# 8. МАСШТАБИРОВАНИЕ
# ============================================================

# Масштабированное время
X_scale = X * t_scale_coef

# Масштабированные значения выходного сигнала
Y_scale = Y * Y_scale_coef


# ============================================================
# 9. СТОЛБЕЦ Y*
# Как в таблице из примера
# ============================================================

Y_star = np.zeros(len(Y_scale))

Y_star[1:] = np.diff(Y_scale)


# ============================================================
# 10. ВЫВОД ТАБЛИЦЫ КАК В ОБРАЗЦЕ
# ============================================================

print("\n")
print("=" * 70)
print("ТАБУЛИРОВАННЫЕ ЗНАЧЕНИЯ ФУНКЦИИ")
print("=" * 70)

print(
    f"{'X':>8}"
    f"{'Y':>10}"
    f"{'X scale':>14}"
    f"{'Y scale':>14}"
    f"{'Y*':>14}"
)

print("-" * 70)

for x, y, xs, ys, dy in zip(
        X,
        Y,
        X_scale,
        Y_scale,
        Y_star
):

    print(
        f"{x:8.1f}"
        f"{y:10.2f}"
        f"{xs:14.1f}"
        f"{ys:14.1f}"
        f"{dy:14.1f}"
    )

print("-" * 70)


print("\nПАРАМЕТРЫ ТАБЛИЦЫ:")

print(f"Ymax     = {Y_max:.1f}")
print(f"k        = {k:.5f}")

print(f"td       = {tau_graph:.2f}")
print(f"T        = {T_graph:.2f}")

print(f"td_scale = {tau:.1f}")
print(f"T_scale  = {T:.1f}")

print(f"Y scale  = {Y_scale_coef}")
print(f"t scale  = {t_scale_coef}")
print(f"delta X  = {delta_X}")


# ============================================================
# 11. СОЗДАНИЕ DATAFRAME
# ============================================================

table = pd.DataFrame({

    "X": X,

    "Y": Y,

    "X scale": X_scale,

    "Y scale": Y_scale,

    "Y*": Y_star

})


print("\nТАБЛИЦА PANDAS:")
print(table.to_string(index=False))


# ============================================================
# 12. СОХРАНЕНИЕ ТАБЛИЦЫ В EXCEL
# ============================================================

table.to_excel(
    "table_variant_4.xlsx",
    index=False
)

print(
    "\nТаблица сохранена в:"
    " table_variant_4.xlsx"
)


# ============================================================
# 13. РАСЧЕТНЫЕ ЗНАЧЕНИЯ МОДЕЛИ
# В ТОЧКАХ ЭКСПЕРИМЕНТА
# ============================================================

Y_calc = model(X_scale)


# ============================================================
# 14. ОШИБКА МОДЕЛИ
# ============================================================

error = Y_scale - Y_calc

error_squared = error ** 2


# ============================================================
# 15. RMS / СРЕДНЕКВАДРАТИЧЕСКОЕ ОТКЛОНЕНИЕ
# ============================================================

S = np.sqrt(
    np.mean(error_squared)
)


print("\n")
print("=" * 80)
print("ОЦЕНКА ТОЧНОСТИ МАТЕМАТИЧЕСКОЙ МОДЕЛИ")
print("=" * 80)

print(
    f"{'t, с':>8}"
    f"{'Y эксп.':>14}"
    f"{'Y расч.':>14}"
    f"{'Ошибка':>14}"
    f"{'Ошибка^2':>14}"
)

print("-" * 80)


for t, y_exp, y_calc, err, err2 in zip(
        X_scale,
        Y_scale,
        Y_calc,
        error,
        error_squared
):

    print(
        f"{t:8.1f}"
        f"{y_exp:14.3f}"
        f"{y_calc:14.3f}"
        f"{err:14.3f}"
        f"{err2:14.3f}"
    )


print("-" * 80)

print(
    f"\nСреднеквадратическое отклонение "
    f"S = {S:.3f}"
)


# ============================================================
# 16. ТАБЛИЦА ОШИБОК
# ============================================================

error_table = pd.DataFrame({

    "t, с": X_scale,

    "Y эксперимент": Y_scale,

    "Y расчет": Y_calc,

    "Ошибка": error,

    "Ошибка^2": error_squared

})


error_table.to_excel(
    "errors_variant_4.xlsx",
    index=False
)


# ============================================================
# 17. ИСХОДНЫЙ ГРАФИК В МАСШТАБЕ 0...10
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    X,
    Y,
    "o-",
    color="blue",
    linewidth=2,
    markersize=5
)

plt.xlabel("t, деления")
plt.ylabel("Y, деления")

plt.title(
    "Исходная экспериментальная кривая\n"
    "Вариант 4"
)

plt.xlim(0, 10)
plt.ylim(0, 10.5)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "02_original_variant_4.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 18. МАСШТАБИРОВАННЫЙ ЭКСПЕРИМЕНТАЛЬНЫЙ ГРАФИК
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    X_scale,
    Y_scale,
    "o-",
    color="orange",
    linewidth=2,
    markersize=5
)

plt.xlabel("t, с")
plt.ylabel("Y(t)")

plt.title(
    "Экспериментальная кривая в реальном масштабе\n"
    "Вариант 4"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "03_scaled_variant_4.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 19. СРАВНЕНИЕ ЭКСПЕРИМЕНТА И РАСЧЕТНОЙ МОДЕЛИ
# ============================================================

plt.figure(figsize=(10, 6))


# Экспериментальные данные
plt.plot(
    X_scale,
    Y_scale,
    "o-",
    color="orange",
    linewidth=2,
    markersize=5,
    label="Экспериментальная кривая"
)


# Математическая модель
plt.plot(
    t_model,
    Y_model,
    color="green",
    linewidth=2,
    label="Расчетная модель"
)


plt.axhline(
    Y_max,
    color="gray",
    linestyle="--",
    linewidth=1
)


plt.xlabel("t, с")
plt.ylabel("Y(t)")


plt.title(
    "Сравнение экспериментальной и расчетной кривых\n"
    f"Вариант 4, S = {S:.3f}"
)


plt.grid(True)

plt.legend()

plt.tight_layout()


plt.savefig(
    "04_comparison_variant_4.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 20. ГРАФИК ОШИБКИ
# ============================================================

plt.figure(figsize=(9, 5))


plt.plot(
    X_scale,
    error,
    "o-",
    color="red",
    linewidth=2
)


plt.axhline(
    0,
    color="black",
    linewidth=1
)


plt.xlabel("t, с")
plt.ylabel("Yэксп - Yрасч")


plt.title(
    "Ошибка математической модели\n"
    f"S = {S:.3f}"
)


plt.grid(True)

plt.tight_layout()


plt.savefig(
    "05_error_variant_4.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 21. ОБЩАЯ ТАБЛИЦА ДЛЯ ОТЧЕТА
# ============================================================

full_table = pd.DataFrame({

    "X": X,

    "Y": Y,

    "X scale": X_scale,

    "Y scale": Y_scale,

    "Y*": Y_star,

    "Y расчет": Y_calc,

    "Ошибка": error,

    "Ошибка^2": error_squared

})


full_table.to_excel(
    "full_report_variant_4.xlsx",
    index=False
)


# ============================================================
# 22. ИТОГ
# ============================================================

print("\n")
print("=" * 60)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
print("=" * 60)

print(f"Вариант                    = 4")
print(f"ΔX                         = {delta_X}")
print(f"Ymax                       = {Y_max:.3f}")
print(f"k                          = {k:.5f}")
print(f"tau                        = {tau:.3f} с")
print(f"T                          = {T:.3f} с")
print(f"S (среднекв. отклонение)   = {S:.3f}")

print("\nПередаточная функция:")

print(
    f"W(s) = {k:.5f}/"
    f"({T:.3f}s + 1) * "
    f"exp(-{tau:.3f}s)"
)

print("\nСозданы файлы:")

print("1. 01_model_variant_4.png")
print("2. 02_original_variant_4.png")
print("3. 03_scaled_variant_4.png")
print("4. 04_comparison_variant_4.png")
print("5. 05_error_variant_4.png")
print("6. table_variant_4.xlsx")
print("7. errors_variant_4.xlsx")
print("8. full_report_variant_4.xlsx")

print("=" * 60)
