import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import StateSpace, lsim


# ============================================================
# ПРАКТИЧЕСКАЯ РАБОТА №3
# Практическое получение частотных характеристик
# объекта управления
#
# Вариант 4
# ============================================================


# ============================================================
# 1. ИСХОДНЫЕ ДАННЫЕ
# ============================================================

T2 = 1712.0
T1 = 126.4
tau = 30.0
k = 22.9

A_in = 1.0


print("=" * 75)
print("ПРАКТИЧЕСКАЯ РАБОТА №3")
print("Практическое получение частотных характеристик")
print("Вариант 4")
print("=" * 75)

print("\nИсходные данные:")
print(f"T2  = {T2}")
print(f"T1  = {T1}")
print(f"tau = {tau}")
print(f"k   = {k}")

print("\nПередаточная функция:")
print(
    f"W(s) = {k}/"
    f"({T2}s^2 + {T1}s + 1) * exp(-{tau}s)"
)


# ============================================================
# 2. АНАЛИТИЧЕСКАЯ КОМПЛЕКСНАЯ
# ЧАСТОТНАЯ ХАРАКТЕРИСТИКА
# ============================================================

def W(jw):
    """
    W(j*w) объекта с чистым запаздыванием.
    """

    w = np.asarray(jw, dtype=float)

    denominator = (
        1
        - T2 * w**2
        + 1j * T1 * w
    )

    delay = np.exp(
        -1j * w * tau
    )

    return (
        k / denominator
    ) * delay


# ============================================================
# 3. СТАТИЧЕСКИЙ КОЭФФИЦИЕНТ
# ============================================================

W0 = W(0.0)

k_static = abs(W0)

print("\nСтатический коэффициент:")

print(f"A(0) = {k_static:.6f}")
print(f"k = {k_static:.6f}")


# ============================================================
# 4. ПОИСК ВЕРХНЕЙ ГРАНИЧНОЙ ЧАСТОТЫ
# ============================================================

w_search = np.linspace(
    0.0,
    0.5,
    300000
)

A_search = np.abs(
    W(w_search)
)

Amax = np.max(A_search)

imax = np.argmax(A_search)

w_max = w_search[imax]

A10 = 0.1 * Amax


# Находим ω после максимума,
# где A <= 10% Amax

idx = np.where(
    (w_search > w_max) &
    (A_search <= A10)
)[0]

if len(idx) == 0:
    raise RuntimeError(
        "Верхняя граничная частота не найдена."
    )

w_b = w_search[idx[0]]


print("\n" + "=" * 75)
print("РАБОЧИЙ ДИАПАЗОН")
print("=" * 75)

print(f"Amax       = {Amax:.6f}")
print(f"ω(Amax)    = {w_max:.6f}")
print(f"10% Amax   = {A10:.6f}")
print(f"ωв         = {w_b:.6f} рад/с")


# ============================================================
# 5. СОЗДАЕМ МОДЕЛЬ БЕЗ ЧИСТОГО ЗАПАЗДЫВАНИЯ
#
#             k
# G(s) = -----------------
#        T2*s²+T1*s+1
#
# Задержку tau реализуем отдельно во времени.
# ============================================================

# Передаточная функция преобразована
# в State Space автоматически через scipy

from scipy.signal import TransferFunction

G = TransferFunction(
    [k],
    [T2, T1, 1]
)


# ============================================================
# 6. ФУНКЦИЯ ОЦЕНКИ СИНУСОИДЫ
#
# Ищем:
#
# y(t) = a*sin(wt) + b*cos(wt) + c
#
# Тогда:
#
# A = sqrt(a²+b²)
#
# phi = atan2(b,a)
#
# ============================================================

def fit_sine(t, y, w):

    M = np.column_stack([
        np.sin(w * t),
        np.cos(w * t),
        np.ones_like(t)
    ])

    coef, _, _, _ = np.linalg.lstsq(
        M,
        y,
        rcond=None
    )

    a = coef[0]
    b = coef[1]
    offset = coef[2]

    amplitude = np.sqrt(
        a**2 + b**2
    )

    phase = np.arctan2(
        b,
        a
    )

    return amplitude, phase, offset


# ============================================================
# 7. ФУНКЦИЯ ИМИТАЦИОННОГО ЭКСПЕРИМЕНТА
# ============================================================

def experiment(w):

    # Период гармонического сигнала
    period = 2 * np.pi / w

    # --------------------------------------------------------
    # Моделируем достаточно много периодов,
    # чтобы закончился переходный процесс
    # --------------------------------------------------------

    total_time = max(
        25 * period,
        1200.0
    )

    # --------------------------------------------------------
    # Шаг моделирования
    #
    # Не менее 200 точек на один период.
    # --------------------------------------------------------

    dt = min(
        period / 200,
        0.5
    )

    t = np.arange(
        0,
        total_time + dt,
        dt
    )

    # --------------------------------------------------------
    # Входной сигнал
    # --------------------------------------------------------

    x = A_in * np.sin(
        w * t
    )


    # --------------------------------------------------------
    # Для реализации чистого запаздывания
    # подаем на динамическую часть сигнал
    #
    # x(t-tau)
    # --------------------------------------------------------

    x_delayed = np.zeros_like(t)

    mask = t >= tau

    x_delayed[mask] = (
        A_in *
        np.sin(
            w * (t[mask] - tau)
        )
    )


    # --------------------------------------------------------
    # Моделирование динамической части
    # --------------------------------------------------------

    tout, y, _ = lsim(
        G,
        U=x_delayed,
        T=t
    )


    # --------------------------------------------------------
    # Оставляем последние 8 периодов
    # установившегося режима
    # --------------------------------------------------------

    start_ss = total_time - 8 * period

    ss_mask = tout >= start_ss

    t_ss = tout[ss_mask]

    x_ss = x[ss_mask]

    y_ss = y[ss_mask]


    # --------------------------------------------------------
    # Измеряем амплитуду и фазу входа
    # --------------------------------------------------------

    A_input_measured, phi_in, _ = fit_sine(
        t_ss,
        x_ss,
        w
    )


    # --------------------------------------------------------
    # Измеряем амплитуду и фазу выхода
    # --------------------------------------------------------

    A_output_measured, phi_out, _ = fit_sine(
        t_ss,
        y_ss,
        w
    )


    # --------------------------------------------------------
    # Фазовая разность
    # --------------------------------------------------------

    phi = phi_out - phi_in


    # Приведение к [-pi, pi]
    phi = np.arctan2(
        np.sin(phi),
        np.cos(phi)
    )


    return {
        "w": w,
        "period": period,
        "t": tout,
        "x": x,
        "y": y,
        "t_ss": t_ss,
        "x_ss": x_ss,
        "y_ss": y_ss,
        "Ain": A_input_measured,
        "Aout": A_output_measured,
        "phase_wrapped": phi
    }


# ============================================================
# 8. ВЫБОР ЭКСПЕРИМЕНТАЛЬНЫХ ЧАСТОТ
# ============================================================
#
# ω=0 получаем отдельно статически.
#
# Остальные точки распределяем внутри рабочего диапазона.
# ============================================================

w_exp_nonzero = np.array([
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    1.00
]) * w_b


print("\nЧастоты эксперимента:")

for value in w_exp_nonzero:
    print(f"{value:.7f} рад/с")


# ============================================================
# 9. ПРОВОДИМ ИМИТАЦИОННЫЕ ЭКСПЕРИМЕНТЫ
# ============================================================

results = []

print("\nВыполняется моделирование...")

for index, wi in enumerate(
    w_exp_nonzero,
    start=1
):

    print(
        f"Эксперимент {index}/"
        f"{len(w_exp_nonzero)}: "
        f"ω = {wi:.7f}"
    )

    result = experiment(wi)

    results.append(result)


# ============================================================
# 10. ИЗВЛЕКАЕМ ИЗМЕРЕННЫЕ ДАННЫЕ
# ============================================================

Ain_exp = np.array([
    r["Ain"] for r in results
])

Aout_exp = np.array([
    r["Aout"] for r in results
])

phase_wrapped = np.array([
    r["phase_wrapped"]
    for r in results
])


# ============================================================
# 11. РАЗВОРАЧИВАЕМ ФАЗУ
# ============================================================
#
# Для непрерывной ФЧХ.
# ============================================================

phase_exp = np.unwrap(
    phase_wrapped
)

# Если первая фаза случайно положительная,
# переводим ее к отрицательному запаздыванию.

if phase_exp[0] > 0:
    phase_exp -= 2 * np.pi


# ============================================================
# 12. ЭКСПЕРИМЕНТАЛЬНАЯ АЧХ
# ============================================================

A_exp = (
    Aout_exp /
    Ain_exp
)


# ============================================================
# 13. ВРЕМЕННОЙ СДВИГ
#
# phi = -Delta_t*w
#
# Delta_t = -phi/w
# ============================================================

delta_t_exp = (
    -phase_exp /
    w_exp_nonzero
)


# ============================================================
# 14. Re И Im ИЗ ЭКСПЕРИМЕНТА
# ============================================================

Re_exp = (
    A_exp *
    np.cos(phase_exp)
)

Im_exp = (
    A_exp *
    np.sin(phase_exp)
)


# ============================================================
# 15. ДОБАВЛЯЕМ ТОЧКУ ω=0
# ============================================================

w_exp = np.concatenate([
    [0.0],
    w_exp_nonzero
])

Ain_all = np.concatenate([
    [1.0],
    Ain_exp
])

Aout_all = np.concatenate([
    [k_static],
    Aout_exp
])

A_exp_all = np.concatenate([
    [k_static],
    A_exp
])

delta_t_all = np.concatenate([
    [0.0],
    delta_t_exp
])

phase_exp_all = np.concatenate([
    [0.0],
    phase_exp
])

phase_exp_deg = np.degrees(
    phase_exp_all
)

Re_exp_all = np.concatenate([
    [k_static],
    Re_exp
])

Im_exp_all = np.concatenate([
    [0.0],
    Im_exp
])


# ============================================================
# 16. ТЕОРЕТИЧЕСКИЕ ЗНАЧЕНИЯ
# В ЭКСПЕРИМЕНТАЛЬНЫХ ТОЧКАХ
# ============================================================

W_theory = W(w_exp)

A_theory = np.abs(
    W_theory
)

phase_theory = np.zeros(
    len(w_exp)
)

phase_theory[1:] = np.unwrap(
    np.angle(
        W_theory[1:]
    )
)

# Следим, чтобы фаза соответствовала запаздыванию
if phase_theory[1] > 0:
    phase_theory[1:] -= 2 * np.pi

phase_theory_deg = np.degrees(
    phase_theory
)

Re_theory = np.real(
    W_theory
)

Im_theory = np.imag(
    W_theory
)


# ============================================================
# 17. ОШИБКИ
# ============================================================

error_A = (
    A_exp_all -
    A_theory
)

error_phase = (
    phase_exp_all -
    phase_theory
)


RMS_A = np.sqrt(
    np.mean(
        error_A**2
    )
)

RMS_phase = np.sqrt(
    np.mean(
        error_phase**2
    )
)


# ============================================================
# 18. ОСНОВНАЯ ЭКСПЕРИМЕНТАЛЬНАЯ ТАБЛИЦА
# ============================================================

table = pd.DataFrame({

    "№":
        np.arange(
            1,
            len(w_exp) + 1
        ),

    "ω":
        w_exp,

    "Aвх":
        Ain_all,

    "Aвых":
        Aout_all,

    "A(ω)":
        A_exp_all,

    "Δt":
        delta_t_all,

    "Θ(ω), рад":
        phase_exp_all,

    "Θ(ω), град":
        phase_exp_deg,

    "Re(ω)":
        Re_exp_all,

    "Im(ω)":
        Im_exp_all

})


print("\n")
print("=" * 125)

print(
    "ЭКСПЕРИМЕНТАЛЬНЫЕ "
    "ЧАСТОТНЫЕ ХАРАКТЕРИСТИКИ"
)

print("=" * 125)

print(
    table.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


table.to_excel(
    "01_experiment_variant_4.xlsx",
    index=False
)


# ============================================================
# 19. ТАБЛИЦА СРАВНЕНИЯ
# ============================================================

comparison = pd.DataFrame({

    "ω":
        w_exp,

    "A эксперимент":
        A_exp_all,

    "A расчет":
        A_theory,

    "Ошибка A":
        error_A,

    "Фаза эксперимент":
        phase_exp_all,

    "Фаза расчет":
        phase_theory,

    "Ошибка фазы":
        error_phase,

    "Re эксперимент":
        Re_exp_all,

    "Re расчет":
        Re_theory,

    "Im эксперимент":
        Im_exp_all,

    "Im расчет":
        Im_theory

})


comparison.to_excel(
    "02_comparison_variant_4.xlsx",
    index=False
)


# ============================================================
# 20. РАСЧЕТНЫЕ КРИВЫЕ
# ============================================================

w_calc = np.linspace(
    0,
    w_b,
    3000
)

W_calc = W(
    w_calc
)

A_calc = np.abs(
    W_calc
)

phase_calc = np.zeros(
    len(w_calc)
)

phase_calc[1:] = np.unwrap(
    np.angle(
        W_calc[1:]
    )
)

phase_calc_deg = np.degrees(
    phase_calc
)

Re_calc = np.real(
    W_calc
)

Im_calc = np.imag(
    W_calc
)


# ============================================================
# 21. ГРАФИК ПРИМЕРА ГАРМОНИЧЕСКОГО ЭКСПЕРИМЕНТА
# ============================================================
#
# Используем одну из средних частот.
# ============================================================

example_index = 4

example = results[
    example_index
]

wi = example["w"]

t_ss = example["t_ss"]
x_ss = example["x_ss"]
y_ss = example["y_ss"]

# Показываем последние 3 периода
period = example["period"]

mask_plot = (
    t_ss >= t_ss[-1] - 3 * period
)


plt.figure(
    figsize=(11, 6)
)

plt.plot(
    t_ss[mask_plot],
    x_ss[mask_plot],
    linewidth=2,
    label="Входной сигнал X(t)"
)

plt.plot(
    t_ss[mask_plot],
    y_ss[mask_plot],
    linewidth=2,
    label="Выходной сигнал Y(t)"
)

plt.xlabel("t, с")
plt.ylabel("Амплитуда")

plt.title(
    "Экспериментальное определение "
    "частотных характеристик\n"
    f"ω = {wi:.6f} рад/с"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "01_harmonic_experiment.png",
    dpi=300
)

plt.show()


# ============================================================
# 22. АЧХ
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    w_calc,
    A_calc,
    linewidth=2,
    color="blue",
    label="Расчетная АЧХ"
)

plt.scatter(
    w_exp,
    A_exp_all,
    color="red",
    s=50,
    zorder=5,
    label="Эксперимент"
)

plt.axhline(
    A10,
    linestyle="--",
    color="gray",
    label="10% Amax"
)

plt.axvline(
    w_b,
    linestyle="--",
    color="green",
    label=f"ωв={w_b:.5f}"
)

plt.xlabel("ω, рад/с")
plt.ylabel("A(ω)")

plt.title(
    "Амплитудно-частотная характеристика\n"
    "Вариант 4"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "02_AFC_variant_4.png",
    dpi=300
)

plt.show()


# ============================================================
# 23. ФЧХ В РАДИАНАХ
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    w_calc,
    phase_calc,
    linewidth=2,
    label="Расчетная ФЧХ"
)

plt.scatter(
    w_exp,
    phase_exp_all,
    color="red",
    s=50,
    zorder=5,
    label="Эксперимент"
)

plt.xlabel("ω, рад/с")
plt.ylabel("Θ(ω), рад")

plt.title(
    "Фазо-частотная характеристика\n"
    "Вариант 4"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "03_PFC_variant_4.png",
    dpi=300
)

plt.show()


# ============================================================
# 24. ФЧХ В ГРАДУСАХ
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    w_calc,
    phase_calc_deg,
    linewidth=2,
    label="Расчет"
)

plt.scatter(
    w_exp,
    phase_exp_deg,
    color="red",
    s=50,
    label="Эксперимент"
)

plt.xlabel("ω, рад/с")
plt.ylabel("Θ(ω), град")

plt.title(
    "Фазо-частотная характеристика "
    "в градусах\n"
    "Вариант 4"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "04_phase_degrees.png",
    dpi=300
)

plt.show()


# ============================================================
# 25. КОМПЛЕКСНАЯ ЧАСТОТНАЯ ХАРАКТЕРИСТИКА
# ============================================================

plt.figure(
    figsize=(8, 8)
)

plt.plot(
    Re_calc,
    Im_calc,
    linewidth=2,
    label="Расчетная КЧХ"
)

plt.scatter(
    Re_exp_all,
    Im_exp_all,
    color="red",
    s=50,
    zorder=5,
    label="Эксперимент"
)

for wi, re, im in zip(
    w_exp,
    Re_exp_all,
    Im_exp_all
):

    plt.annotate(
        f"{wi:.4f}",
        (re, im),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

plt.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.axvline(
    0,
    color="black",
    linewidth=0.8
)

plt.xlabel("Re(ω)")
plt.ylabel("Im(ω)")

plt.title(
    "Комплексная частотная характеристика\n"
    "Вариант 4"
)

plt.grid(True)
plt.axis("equal")
plt.legend()
plt.tight_layout()

plt.savefig(
    "05_Nyquist_variant_4.png",
    dpi=300
)

plt.show()


# ============================================================
# 26. СРАВНЕНИЕ ПОГРЕШНОСТЕЙ
# ============================================================

plt.figure(
    figsize=(10, 5)
)

plt.plot(
    w_exp,
    error_A,
    "o-",
    label="Ошибка A(ω)"
)

plt.axhline(
    0,
    color="black",
    linewidth=1
)

plt.xlabel("ω, рад/с")
plt.ylabel("Aэксп - Aрасч")

plt.title(
    "Ошибка экспериментальной АЧХ"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "06_amplitude_error.png",
    dpi=300
)

plt.show()


# ============================================================
# 27. ИТОГ
# ============================================================

print("\n")
print("=" * 75)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
print("=" * 75)

print(
    f"\nW(s) = {k}/"
    f"({T2}s^2 + {T1}s + 1)"
    f"*exp(-{tau}s)"
)

print(
    f"\nСтатический коэффициент "
    f"k = {k_static:.6f}"
)

print(
    f"Amax = {Amax:.6f}"
)

print(
    f"10% Amax = {A10:.6f}"
)

print(
    f"Верхняя частота "
    f"ωв = {w_b:.6f} рад/с"
)

print(
    f"\nRMS АЧХ = {RMS_A:.10f}"
)

print(
    f"RMS ФЧХ = {RMS_phase:.10f} рад"
)


print("\nСозданы файлы:")

print("01_experiment_variant_4.xlsx")
print("02_comparison_variant_4.xlsx")
print("01_harmonic_experiment.png")
print("02_AFC_variant_4.png")
print("03_PFC_variant_4.png")
print("04_phase_degrees.png")
print("05_Nyquist_variant_4.png")
print("06_amplitude_error.png")

print("=" * 75)
