import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import TransferFunction, lsim, step


# ============================================================
# ПРАКТИЧЕСКАЯ РАБОТА №4
#
# Получение приближенных математических моделей
# объектов управления на основе частотных характеристик
# методом Акульшина
#
# Вариант 4
# ============================================================


# ============================================================
# 1. ИСХОДНЫЕ ДАННЫЕ
# ============================================================

T2 = 1712.0
T1 = 126.4
tau = 30.0
K = 22.9

# Амплитуда ступенчатого сигнала
X0 = 1.0

# Количество гармоник по заданию
N = 7


print("=" * 75)
print("ПРАКТИЧЕСКАЯ РАБОТА №4")
print("Метод Акульшина")
print("Вариант 4")
print("=" * 75)

print("\nИсходные данные:")
print(f"T2  = {T2}")
print(f"T1  = {T1}")
print(f"tau = {tau}")
print(f"k   = {K}")
print(f"N   = {N}")
print(f"X0  = {X0}")


print("\nПередаточная функция:")

print(
    f"W(s) = {K}/"
    f"({T2}s^2 + {T1}s + 1)"
    f"*exp(-{tau}s)"
)


# ============================================================
# 2. ДИНАМИЧЕСКАЯ ЧАСТЬ БЕЗ ЗАПАЗДЫВАНИЯ
# ============================================================

G = TransferFunction(
    [K],
    [T2, T1, 1]
)


# ============================================================
# 3. КОМПЛЕКСНАЯ ЧАСТОТНАЯ ХАРАКТЕРИСТИКА
# ============================================================

def W(w):

    w = np.asarray(
        w,
        dtype=float
    )

    denominator = (
        1
        - T2 * w**2
        + 1j * T1 * w
    )

    delay = np.exp(
        -1j * w * tau
    )

    return (
        K / denominator
    ) * delay


# ============================================================
# 4. ОПРЕДЕЛЕНИЕ ВЕРХНЕЙ ГРАНИЧНОЙ ЧАСТОТЫ
#
# A(wв) = 0.1 * Amax
# ============================================================

w_search = np.linspace(
    0,
    0.5,
    500000
)

A_search = np.abs(
    W(w_search)
)

Amax = np.max(
    A_search
)

index_max = np.argmax(
    A_search
)

w_max = w_search[
    index_max
]

A_limit = 0.1 * Amax


indices = np.where(
    (w_search > w_max)
    &
    (A_search <= A_limit)
)[0]


if len(indices) == 0:

    raise RuntimeError(
        "Не удалось найти ωв"
    )


w_b = w_search[
    indices[0]
]


print("\n" + "=" * 75)
print("ВЕРХНЯЯ ГРАНИЧНАЯ ЧАСТОТА")
print("=" * 75)

print(f"Amax       = {Amax:.6f}")
print(f"10% Amax   = {A_limit:.6f}")
print(f"ωв         = {w_b:.6f} рад/ед.вр.")


# ============================================================
# 5. ЧАСТОТА ПРЯМОУГОЛЬНОЙ ВОЛНЫ
#
# ω0 = ωв / (2N)
# ============================================================

w0 = (
    w_b /
    (2 * N)
)


# Период входного сигнала
period_input = (
    2 * np.pi /
    w0
)


print("\n" + "=" * 75)
print("ПАРАМЕТРЫ ВХОДНОГО СИГНАЛА")
print("=" * 75)

print(
    f"ω0 = ωв/(2N)"
    f" = {w0:.8f} рад/ед.вр."
)

print(
    f"T = 2π/ω0"
    f" = {period_input:.4f} ед.вр."
)


# ============================================================
# 6. ПОСТОЯННАЯ СОСТАВЛЯЮЩА
#
# Y0 = A(0)*X0/2
# ============================================================

A0 = abs(
    W(0)
)

Y0 = (
    A0 * X0 / 2
)


print("\nПостоянная составляющая:")

print(
    f"Y0 = A(0)*X0/2"
    f" = {Y0:.6f}"
)


# ============================================================
# 7. НОМЕРА ГАРМОНИК
# ============================================================

harmonics = np.array([
    1,
    3,
    5,
    7,
    9,
    11,
    13
])


# Частоты гармоник
w_h = (
    harmonics * w0
)


# ============================================================
# 8. АМПЛИТУДЫ ВХОДНЫХ ГАРМОНИК
#
# Aвх_k = 2*X0/(pi*k)
# ============================================================

Ain_h = (
    2 * X0
    /
    (np.pi * harmonics)
)


# ============================================================
# 9. ФУНКЦИЯ ОЦЕНКИ ГАРМОНИКИ
#
# y = a*sin(wt) + b*cos(wt) + c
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

    amplitude = np.sqrt(
        a**2 + b**2
    )

    phase = np.arctan2(
        b,
        a
    )

    return amplitude, phase


# ============================================================
# 10. ИМИТАЦИЯ РЕАКЦИИ НА ОДНУ ГАРМОНИКУ
# ============================================================

def harmonic_experiment(
        harmonic,
        w,
        amplitude):

    # Период данной гармоники
    period = (
        2 * np.pi / w
    )

    # Достаточно долгое моделирование
    total_time = max(
        25 * period,
        1500
    )

    # Шаг времени
    dt = min(
        period / 250,
        0.5
    )

    t = np.arange(
        0,
        total_time + dt,
        dt
    )


    # --------------------------------------------------------
    # Входная гармоника
    # --------------------------------------------------------

    x = (
        amplitude
        *
        np.sin(w * t)
    )


    # --------------------------------------------------------
    # Реализация транспортного запаздывания
    # --------------------------------------------------------

    x_delay = np.zeros_like(
        t
    )

    mask = (
        t >= tau
    )

    x_delay[mask] = (
        amplitude
        *
        np.sin(
            w *
            (t[mask] - tau)
        )
    )


    # --------------------------------------------------------
    # Реакция объекта
    # --------------------------------------------------------

    tout, y, _ = lsim(
        G,
        U=x_delay,
        T=t
    )


    # --------------------------------------------------------
    # Берем последние 8 периодов
    # --------------------------------------------------------

    t_start = (
        total_time
        - 8 * period
    )

    steady_mask = (
        tout >= t_start
    )

    ts = tout[
        steady_mask
    ]

    xs = x[
        steady_mask
    ]

    ys = y[
        steady_mask
    ]


    # --------------------------------------------------------
    # Определение параметров входа
    # --------------------------------------------------------

    Ain_meas, phase_in = (
        fit_sine(
            ts,
            xs,
            w
        )
    )


    # --------------------------------------------------------
    # Определение параметров выхода
    # --------------------------------------------------------

    Aout_meas, phase_out = (
        fit_sine(
            ts,
            ys,
            w
        )
    )


    phase = (
        phase_out
        - phase_in
    )


    # Фаза сначала в [-pi,pi]
    phase = np.arctan2(
        np.sin(phase),
        np.cos(phase)
    )


    return {
        "harmonic": harmonic,
        "w": w,
        "Ain": Ain_meas,
        "Aout": Aout_meas,
        "phase_wrapped": phase,
        "t": tout,
        "x": x,
        "y": y,
        "period": period
    }


# ============================================================
# 11. ПРОВЕДЕНИЕ ЭКСПЕРИМЕНТОВ
# ============================================================

results = []

print("\n" + "=" * 75)
print("МОДЕЛИРОВАНИЕ ГАРМОНИК")
print("=" * 75)


for h, wh, ain in zip(
        harmonics,
        w_h,
        Ain_h):

    print(
        f"Гармоника {h:2d}: "
        f"ω={wh:.7f}, "
        f"Aвх={ain:.7f}"
    )

    result = harmonic_experiment(
        h,
        wh,
        ain
    )

    results.append(
        result
    )


# ============================================================
# 12. ПОЛУЧЕНИЕ ЭКСПЕРИМЕНТАЛЬНЫХ ДАННЫХ
# ============================================================

Ain_exp = np.array([
    r["Ain"]
    for r in results
])

Aout_exp = np.array([
    r["Aout"]
    for r in results
])

phase_wrapped = np.array([
    r["phase_wrapped"]
    for r in results
])


# ============================================================
# 13. РАЗВОРАЧИВАНИЕ ФАЗЫ
# ============================================================

phase_exp = np.unwrap(
    phase_wrapped
)


# Система запаздывающая,
# поэтому первая фаза должна быть отрицательной.

if phase_exp[0] > 0:

    phase_exp = (
        phase_exp
        - 2*np.pi
    )


# ============================================================
# 14. ВРЕМЕННОЙ СДВИГ
#
# phi = -Delta*t * w
#
# Delta t = -phi/w
# ============================================================

delta_t = (
    -phase_exp /
    w_h
)


# ============================================================
# 15. ФАЗА В ГРАДУСАХ
# ============================================================

phase_deg = np.degrees(
    phase_exp
)


# ============================================================
# 16. КОЭФФИЦИЕНТ ПЕРЕДАЧИ A(w)
# ============================================================

A_frequency = (
    Aout_exp /
    Ain_exp
)


# ============================================================
# 17. Re(w) И Im(w)
# ============================================================

Re = (
    A_frequency
    *
    np.cos(
        phase_exp
    )
)

Im = (
    A_frequency
    *
    np.sin(
        phase_exp
    )
)


# ============================================================
# 18. ТАБЛИЦА ИЗ ЗАДАНИЯ
# ============================================================

table = pd.DataFrame({

    "Номер гармоники k":
        harmonics,

    "k*ω0, рад/ед.вр":
        w_h,

    "Aвх":
        Ain_exp,

    "Aвых":
        Aout_exp,

    "Δt, ед.вр":
        delta_t,

    "φ(kω0), рад":
        phase_exp,

    "φ(kω0), град":
        phase_deg,

    "Re(ω)":
        Re,

    "Im(ω)":
        Im
})


print("\n")
print("=" * 130)
print("ЭКСПЕРИМЕНТАЛЬНЫЕ ДАННЫЕ ДЛЯ МЕТОДА АКУЛЬШИНА")
print("=" * 130)

print(
    table.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


table.to_excel(
    "01_Akulshin_table_variant_4.xlsx",
    index=False
)


# ============================================================
# 19. РАСЧЕТ ЭТАЛОННОЙ КРИВОЙ РАЗГОНА
# ============================================================
#
# Сначала рассчитывается система без задержки,
# затем кривая сдвигается вправо на tau.
# ============================================================

t_end = (
    period_input / 2
)

dt_curve = 0.2

t_curve = np.arange(
    0,
    t_end + dt_curve,
    dt_curve
)


# Реакция динамической части
# на единичную ступень
t_dynamic = np.arange(
    0,
    t_end + dt_curve,
    dt_curve
)

_, y_dynamic = step(
    G,
    T=t_dynamic
)


# Добавление чистого запаздывания
Y_reference = np.zeros_like(
    t_curve
)

mask = (
    t_curve >= tau
)

Y_reference[mask] = np.interp(
    t_curve[mask] - tau,
    t_dynamic,
    y_dynamic
)


# Учитываем X0
Y_reference = (
    X0 *
    Y_reference
)


# ============================================================
# 20. КРИВАЯ АКУЛЬШИНА
#
# Y(t) =
#
# A(0)X0/2 +
# sum[
# 2X0/pi *
# A(k*w0)/k *
# sin(k*w0*t + phi(k*w0))
# ]
# ============================================================

Y_akulshin = np.full_like(
    t_curve,
    Y0,
    dtype=float
)


for h, wh, Af, phase in zip(
        harmonics,
        w_h,
        A_frequency,
        phase_exp):

    Y_akulshin += (

        (2 * X0 / np.pi)
        *
        (Af / h)
        *
        np.sin(
            wh * t_curve
            + phase
        )

    )


# ============================================================
# 21. RMS
#
# Согласно заданию сравниваем
# экспериментальную (Акульшина)
# и расчетную исходную кривые.
# ============================================================

error = (
    Y_akulshin
    -
    Y_reference
)

RMS = np.sqrt(
    np.mean(
        error**2
    )
)


# Дополнительно относительное RMS
relative_RMS = (
    RMS / K * 100
)


print("\n" + "=" * 75)
print("ОЦЕНКА ТОЧНОСТИ")
print("=" * 75)

print(
    f"RMS = {RMS:.8f}"
)

print(
    f"Относительное RMS = "
    f"{relative_RMS:.5f} %"
)


# ============================================================
# 22. ТАБЛИЦА КРИВЫХ РАЗГОНА
# ============================================================

curve_table = pd.DataFrame({

    "t":
        t_curve,

    "Y расчетная":
        Y_reference,

    "Y Акульшина":
        Y_akulshin,

    "Ошибка":
        error,

    "Ошибка^2":
        error**2
})


curve_table.to_excel(
    "02_curves_variant_4.xlsx",
    index=False
)


# ============================================================
# 23. ГРАФИК ЭТАЛОННОЙ КРИВОЙ РАЗГОНА
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    t_curve,
    Y_reference,
    color="black",
    linewidth=2
)

plt.xlabel(
    "t, ед. вр."
)

plt.ylabel(
    "Y(t)"
)

plt.title(
    "Расчетная кривая разгона объекта\n"
    "Вариант 4"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "01_reference_curve.png",
    dpi=300
)

plt.show()


# ============================================================
# 24. АЧХ И ВЕРХНЯЯ ГРАНИЧНАЯ ЧАСТОТА
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    w_search,
    A_search,
    color="blue",
    linewidth=2,
    label="A(ω)"
)

plt.axhline(
    A_limit,
    color="red",
    linestyle="--",
    label="10% Amax"
)

plt.axvline(
    w_b,
    color="green",
    linestyle="--",
    label=f"ωв={w_b:.6f}"
)

plt.xlim(
    0,
    w_b * 1.5
)

plt.xlabel(
    "ω, рад/ед. вр."
)

plt.ylabel(
    "A(ω)"
)

plt.title(
    "Определение верхней граничной частоты"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    "02_upper_frequency.png",
    dpi=300
)

plt.show()


# ============================================================
# 25. ГРАФИК ПЕРВОЙ ГАРМОНИКИ
# ============================================================

first = results[0]

period_first = first["period"]

mask_first = (
    first["t"]
    >= first["t"][-1]
    - 3 * period_first
)


plt.figure(
    figsize=(11, 6)
)


plt.plot(
    first["t"][mask_first],
    first["x"][mask_first],
    linewidth=2,
    label="Входной сигнал"
)

plt.plot(
    first["t"][mask_first],
    first["y"][mask_first],
    linewidth=2,
    label="Выходной сигнал"
)

plt.xlabel(
    "t, ед. вр."
)

plt.ylabel(
    "Амплитуда"
)

plt.title(
    "Эксперимент для первой гармоники\n"
    f"ω0={w0:.6f} рад/ед.вр."
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    "03_first_harmonic.png",
    dpi=300
)

plt.show()


# ============================================================
# 26. СРАВНЕНИЕ КРИВЫХ РАЗГОНА
# ============================================================

plt.figure(
    figsize=(11, 7)
)


plt.plot(
    t_curve,
    Y_reference,
    color="black",
    linewidth=2.5,
    label="Расчетная кривая"
)


plt.plot(
    t_curve,
    Y_akulshin,
    color="red",
    linewidth=1.8,
    linestyle="--",
    label="Метод Акульшина"
)


plt.xlabel(
    "t, ед. вр."
)

plt.ylabel(
    "Y(t)"
)


plt.title(
    "Сравнение расчетной и экспериментальной "
    "кривых разгона\n"
    f"Вариант 4, RMS={RMS:.5f}"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    "04_curves_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 27. ГРАФИК ОШИБКИ
# ============================================================

plt.figure(
    figsize=(10, 5)
)

plt.plot(
    t_curve,
    error,
    color="purple",
    linewidth=1.5
)

plt.axhline(
    0,
    color="black",
    linewidth=1
)

plt.xlabel(
    "t, ед. вр."
)

plt.ylabel(
    "YАкульшина - Yрасчет"
)

plt.title(
    "Ошибка восстановления кривой разгона"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "05_error.png",
    dpi=300
)

plt.show()


# ============================================================
# 28. ИТОГОВЫЕ РЕЗУЛЬТАТЫ
# ============================================================

print("\n")
print("=" * 75)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
print("=" * 75)


print(
    f"\nW(s) = {K}/"
    f"({T2}s^2 + {T1}s + 1)"
    f"*exp(-{tau}s)"
)

print(
    f"\nA(0) = {A0:.6f}"
)

print(
    f"ωв = {w_b:.8f} рад/ед.вр."
)

print(
    f"N = {N}"
)

print(
    f"ω0 = {w0:.8f} рад/ед.вр."
)

print(
    f"T входного сигнала = "
    f"{period_input:.6f} ед.вр."
)

print(
    f"Y0 = {Y0:.6f}"
)

print(
    f"\nRMS = {RMS:.8f}"
)

print(
    f"Относительное RMS = "
    f"{relative_RMS:.5f}%"
)


print("\nСозданы файлы:")

print(
    "01_Akulshin_table_variant_4.xlsx"
)

print(
    "02_curves_variant_4.xlsx"
)

print(
    "01_reference_curve.png"
)

print(
    "02_upper_frequency.png"
)

print(
    "03_first_harmonic.png"
)

print(
    "04_curves_comparison.png"
)

print(
    "05_error.png"
)


print("=" * 75)
