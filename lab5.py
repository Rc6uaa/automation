import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


# ============================================================
# ПРАКТИЧЕСКАЯ РАБОТА №5
#
# Расчет настроечных параметров автоматического регулятора
# методом расширенных комплексных частотных характеристик
#
# Вариант 4
# Закон регулирования: ПИД
# ============================================================


# ============================================================
# 1. ИСХОДНЫЕ ДАННЫЕ
# ============================================================

T2 = 1712.0
T1 = 126.4
tau = 30.0
K = 22.9

psi_target = 0.95

# psi = 1 - exp(-2*pi*m)
# m = -ln(1-psi)/(2*pi)

m = (
    -np.log(1.0 - psi_target)
    /
    (2.0 * np.pi)
)


print("=" * 80)
print("ПРАКТИЧЕСКАЯ РАБОТА №5")
print("Метод расширенных комплексных частотных характеристик")
print("Вариант 4")
print("=" * 80)

print("\nИсходные данные:")
print(f"T2  = {T2}")
print(f"T1  = {T1}")
print(f"tau = {tau}")
print(f"k   = {K}")
print(f"psi = {psi_target}")
print(f"m   = {m:.9f}")

print("\nПередаточная функция объекта:")

print(
    f"Wоб(s) = "
    f"{K}/({T2}s^2 + {T1}s + 1)"
    f"*exp(-{tau}s)"
)


# ============================================================
# 2. РАСШИРЕННАЯ КОМПЛЕКСНАЯ ЧАСТОТА
#
# s = (j-m)*omega
# ============================================================

def W_extended(omega):

    p = (
        -m + 1j
    ) * omega

    return (
        K
        /
        (
            T2 * p**2
            +
            T1 * p
            +
            1.0
        )
        *
        np.exp(
            -tau * p
        )
    )


# ============================================================
# 3. ФОРМУЛЫ (8) ДЛЯ ПИД-РЕГУЛЯТОРА
#
# R(s) = C1 + C0/s + C2*s
#
# C0 = w(1+m^2)Im(1/W) +
#      C2*w^2(1+m^2)
#
# C1 = -Re(1/W) +
#      m*Im(1/W) +
#      2*C2*m*w
# ============================================================

def pid_parameters(
        omega,
        C2):

    W1 = (
        1.0
        /
        W_extended(omega)
    )

    C0 = (
        omega
        * (1.0 + m**2)
        * np.imag(W1)
        +
        C2
        * omega**2
        * (1.0 + m**2)
    )

    C1 = (
        -np.real(W1)
        +
        m
        * np.imag(W1)
        +
        2.0
        * C2
        * m
        * omega
    )

    return (
        float(C0),
        float(C1)
    )


# ============================================================
# 4. ВЕКТОРНЫЙ РАСЧЕТ КРС
# ============================================================

def krs_curve(
        C2,
        w_min=1e-5,
        w_max=0.06,
        n=6000):

    omega = np.linspace(
        w_min,
        w_max,
        n
    )

    p = (
        -m + 1j
    ) * omega

    W = (
        K
        /
        (
            T2 * p**2
            +
            T1 * p
            +
            1.0
        )
        *
        np.exp(
            -tau * p
        )
    )

    W1 = (
        1.0 / W
    )

    C0 = (
        omega
        * (1.0 + m**2)
        * np.imag(W1)
        +
        C2
        * omega**2
        * (1.0 + m**2)
    )

    C1 = (
        -np.real(W1)
        +
        m
        * np.imag(W1)
        +
        2.0
        * C2
        * m
        * omega
    )

    return (
        omega,
        C0,
        C1
    )


# ============================================================
# 5. ПЕРВЫЙ ПОЛОЖИТЕЛЬНЫЙ ВИТОК КРС
# ============================================================

def first_positive_segment(
        C2,
        w_min=1e-5,
        w_max=0.06,
        n=6000):

    (
        omega,
        C0,
        C1
    ) = krs_curve(
        C2,
        w_min=w_min,
        w_max=w_max,
        n=n
    )

    valid = (
        np.isfinite(C0)
        &
        np.isfinite(C1)
        &
        (C0 >= 0.0)
        &
        (C1 >= 0.0)
    )

    indices = np.where(
        valid
    )[0]

    if len(indices) == 0:

        return (
            np.array([]),
            np.array([]),
            np.array([])
        )

    breaks = np.where(
        np.diff(indices) > 1
    )[0] + 1

    groups = np.split(
        indices,
        breaks
    )

    for group in groups:

        if len(group) >= 10:

            return (
                omega[group],
                C0[group],
                C1[group]
            )

    return (
        np.array([]),
        np.array([]),
        np.array([])
    )


# ============================================================
# 6. МОДЕЛИРОВАНИЕ ЗАМКНУТОЙ СИСТЕМЫ
#
# Объект:
#
# T2*y'' + T1*y' + y = K*q(t-tau)
#
# q = u + d
#
# ПИД:
#
# u = C1*e + C0*Integral(e) + C2*de/dt
#
# При постоянном задании:
#
# de/dt = -dy/dt
# ============================================================

def simulate_system(
        C0,
        C1,
        C2,
        mode="disturbance",
        t_end=2000.0,
        dt=0.1):

    delay_float = (
        tau / dt
    )

    delay_steps = int(
        round(delay_float)
    )

    if abs(
        delay_float
        -
        delay_steps
    ) > 1e-10:

        raise ValueError(
            "Необходимо, чтобы tau/dt "
            "было целым числом."
        )

    n = (
        int(
            round(
                t_end / dt
            )
        )
        +
        1
    )

    t = (
        np.arange(n)
        *
        dt
    )

    # Выход объекта
    y = np.zeros(n)

    # Производная выхода
    v = np.zeros(n)

    # Интеграл ошибки
    z = np.zeros(n)

    # Управление
    u = np.zeros(n)

    # Полный вход объекта
    q = np.zeros(n)


    if mode == "setpoint":

        reference = 1.0
        disturbance = 0.0

    elif mode == "disturbance":

        reference = 0.0
        disturbance = 1.0

    else:

        raise ValueError(
            "mode должен быть "
            "'setpoint' или 'disturbance'"
        )


    for i in range(
        n - 1
    ):

        e = (
            reference
            -
            y[i]
        )

        # ----------------------------------------------------
        # ПИД-регулятор
        # ----------------------------------------------------

        u[i] = (
            C1 * e
            +
            C0 * z[i]
            -
            C2 * v[i]
        )

        # ----------------------------------------------------
        # Вход объекта
        # ----------------------------------------------------

        q[i] = (
            u[i]
            +
            disturbance
        )

        # ----------------------------------------------------
        # Транспортное запаздывание
        # ----------------------------------------------------

        index_delay = (
            i
            -
            delay_steps
        )

        if index_delay >= 0:

            q_delay = q[
                index_delay
            ]

        else:

            q_delay = 0.0

        # ----------------------------------------------------
        # Дифференциальное уравнение объекта
        # ----------------------------------------------------

        acceleration = (
            K * q_delay
            -
            T1 * v[i]
            -
            y[i]
        ) / T2

        # ----------------------------------------------------
        # Полунеявная схема Эйлера
        # ----------------------------------------------------

        v[i + 1] = (
            v[i]
            +
            acceleration * dt
        )

        y[i + 1] = (
            y[i]
            +
            v[i + 1] * dt
        )

        z[i + 1] = (
            z[i]
            +
            e * dt
        )

        # ----------------------------------------------------
        # Защита от расходимости
        # ----------------------------------------------------

        if (
            not np.isfinite(
                y[i + 1]
            )
            or
            abs(
                y[i + 1]
            ) > 1e4
        ):

            return None


    e = (
        reference
        -
        y[-1]
    )

    u[-1] = (
        C1 * e
        +
        C0 * z[-1]
        -
        C2 * v[-1]
    )


    return (
        t,
        y,
        u
    )


# ============================================================
# 7. СТЕПЕНЬ ЗАТУХАНИЯ
#
# psi = (A1-A3)/A1
#
# A1 и A3 — соседние одноименные амплитуды
# относительно установившегося значения.
# ============================================================

def damping_degree(
        t,
        y,
        final_value):

    deviation = (
        y
        -
        final_value
    )

    scale = float(
        np.max(
            np.abs(
                deviation
            )
        )
    )

    if (
        not np.isfinite(scale)
        or
        scale < 1e-12
    ):

        return (
            np.nan,
            np.nan,
            np.nan,
            []
        )

    prominence = (
        0.001
        *
        scale
    )


    # --------------------------------------------------------
    # Положительные максимумы
    # --------------------------------------------------------

    peaks_pos, _ = find_peaks(
        deviation,
        prominence=prominence
    )

    positive = [
        int(i)
        for i in peaks_pos
        if (
            deviation[i]
            >
            0.001 * scale
        )
    ]


    # --------------------------------------------------------
    # Отрицательные минимумы
    # --------------------------------------------------------

    peaks_neg, _ = find_peaks(
        -deviation,
        prominence=prominence
    )

    negative = [
        int(i)
        for i in peaks_neg
        if (
            -deviation[i]
            >
            0.001 * scale
        )
    ]


    candidates = []


    # --------------------------------------------------------
    # Положительные одноименные амплитуды
    # --------------------------------------------------------

    if len(positive) >= 2:

        i1 = positive[0]
        i3 = positive[1]

        A1 = float(
            deviation[i1]
        )

        A3 = float(
            deviation[i3]
        )

        if A1 > 0.0:

            psi = (
                A1 - A3
            ) / A1

            candidates.append(
                (
                    i1,
                    psi,
                    A1,
                    A3,
                    [i1, i3]
                )
            )


    # --------------------------------------------------------
    # Отрицательные одноименные амплитуды
    # --------------------------------------------------------

    if len(negative) >= 2:

        i1 = negative[0]
        i3 = negative[1]

        A1 = float(
            -deviation[i1]
        )

        A3 = float(
            -deviation[i3]
        )

        if A1 > 0.0:

            psi = (
                A1 - A3
            ) / A1

            candidates.append(
                (
                    i1,
                    psi,
                    A1,
                    A3,
                    [i1, i3]
                )
            )


    if len(candidates) == 0:

        return (
            np.nan,
            np.nan,
            np.nan,
            []
        )


    # Берем пару одноименных экстремумов,
    # которая появилась первой

    candidates.sort(
        key=lambda x: x[0]
    )

    (
        _,
        psi,
        A1,
        A3,
        indices
    ) = candidates[0]


    return (
        float(psi),
        float(A1),
        float(A3),
        indices
    )


# ============================================================
# 8. ВРЕМЯ ПЕРЕХОДНОГО ПРОЦЕССА
#
# es = 5% от максимального динамического отклонения.
# ============================================================

def settling_time(
        t,
        y,
        final_value):

    deviation = np.abs(
        y
        -
        final_value
    )

    dynamic_amplitude = float(
        np.max(
            deviation
        )
    )

    if dynamic_amplitude < 1e-12:
        return 0.0

    tolerance = (
        0.05
        *
        dynamic_amplitude
    )

    outside = np.where(
        deviation
        >
        tolerance
    )[0]

    if len(outside) == 0:
        return 0.0

    last_index = int(
        outside[-1]
    )

    if (
        last_index
        >=
        len(t) - 1
    ):

        return np.nan

    return float(
        t[
            last_index + 1
        ]
    )


# ============================================================
# 9. ИНТЕГРАЛЬНЫЙ КВАДРАТИЧНЫЙ КРИТЕРИЙ
#
# I2 = Integral Y^2 dt до Tпп.
# ============================================================

def calculate_I2(
        t,
        signal,
        Tpp):

    if not np.isfinite(
        Tpp
    ):

        return np.inf

    if Tpp <= 0:
        return 0.0

    index = np.searchsorted(
        t,
        Tpp,
        side="right"
    )

    index = min(
        index,
        len(t)
    )

    if index < 2:
        return 0.0

    return float(
        np.trapezoid(
            signal[:index]**2,
            t[:index]
        )
    )


# ============================================================
# 10. ОЦЕНКА КАНДИДАТА ПО ВОЗМУЩЕНИЮ
# ============================================================

def evaluate_candidate(
        C0,
        C1,
        C2,
        t_end=2000.0,
        dt=0.1):

    result = simulate_system(
        C0,
        C1,
        C2,
        mode="disturbance",
        t_end=t_end,
        dt=dt
    )

    if result is None:
        return None

    (
        t,
        y,
        u
    ) = result


    if (
        np.any(
            ~np.isfinite(y)
        )
        or
        np.max(
            np.abs(y)
        ) > 100.0
    ):

        return None


    Tpp = settling_time(
        t,
        y,
        0.0
    )

    if not np.isfinite(
        Tpp
    ):

        return None


    I2 = calculate_I2(
        t,
        y,
        Tpp
    )

    if not np.isfinite(
        I2
    ):

        return None


    (
        psi,
        A1,
        A3,
        peaks
    ) = damping_degree(
        t,
        y,
        0.0
    )


    return {

        "C0":
            float(C0),

        "C1":
            float(C1),

        "C2":
            float(C2),

        "I2":
            float(I2),

        "Tpp":
            float(Tpp),

        "psi":
            (
                float(psi)
                if np.isfinite(psi)
                else np.nan
            )
    }


# ============================================================
# 11. ПОИСК ПО КРС ДЛЯ ФИКСИРОВАННОГО C2
#
# Одновременно:
#
# best_method   - минимум I2;
#
# best_required - минимум I2 при psi >= psi_target.
# ============================================================

def search_on_curve(
        C2,
        points=60,
        t_end=2000.0,
        dt=0.1):

    (
        omega,
        C0_curve,
        C1_curve
    ) = first_positive_segment(
        C2,
        n=5000
    )

    if len(omega) < 10:

        return (
            None,
            None,
            []
        )


    start = max(
        1,
        int(
            0.01
            *
            len(omega)
        )
    )

    end = min(
        len(omega) - 2,
        int(
            0.99
            *
            len(omega)
        )
    )

    if end <= start:

        return (
            None,
            None,
            []
        )


    indices = np.unique(
        np.linspace(
            start,
            end,
            min(
                points,
                end - start + 1
            )
        ).astype(int)
    )


    best_method = None
    best_required = None

    rows = []


    for index in indices:

        C0_test = float(
            C0_curve[index]
        )

        C1_test = float(
            C1_curve[index]
        )

        omega_test = float(
            omega[index]
        )


        if (
            C0_test <= 0.0
            or
            C1_test <= 0.0
            or
            C0_test > 0.05
            or
            C1_test > 1.0
        ):

            continue


        result = evaluate_candidate(
            C0_test,
            C1_test,
            C2,
            t_end=t_end,
            dt=dt
        )


        if result is None:
            continue


        result["omega"] = (
            omega_test
        )

        rows.append(
            result
        )


        # ----------------------------------------------------
        # Минимум I2
        # ----------------------------------------------------

        if (
            best_method is None
            or
            result["I2"]
            <
            best_method["I2"]
        ):

            best_method = (
                result.copy()
            )


        # ----------------------------------------------------
        # Минимум I2 при psi >= psi_target
        # ----------------------------------------------------

        if (
            np.isfinite(
                result["psi"]
            )
            and
            result["psi"]
            >=
            psi_target
        ):

            if (
                best_required is None
                or
                result["I2"]
                <
                best_required["I2"]
            ):

                best_required = (
                    result.copy()
                )


    return (
        best_method,
        best_required,
        rows
    )


# ============================================================
# 12. БЫСТРЫЙ ОБЗОР I2(C2)
#
# Нужен для определения области минимума.
#
# Это НЕ финальные значения.
# ============================================================

print("\n")
print("=" * 80)
print("БЫСТРЫЙ ОБЗОР I2(C2)")
print("=" * 80)


overview_rows = []


for C2_test in np.arange(
        4.5,
        6.51,
        0.10):

    (
        best_method,
        _,
        _
    ) = search_on_curve(
        C2_test,
        points=35,
        t_end=1800.0,
        dt=0.20
    )


    if best_method is None:
        continue


    overview_rows.append(
        best_method
    )


    print(
        f"C2={C2_test:5.2f}   "
        f"I2≈{best_method['I2']:9.3f}"
    )


if len(overview_rows) == 0:

    raise RuntimeError(
        "Обзорный поиск не дал результатов."
    )


overview_df = pd.DataFrame(
    overview_rows
)


overview_minimum = (
    overview_df
    .loc[
        overview_df[
            "I2"
        ].idxmin()
    ]
    .to_dict()
)


print("\nОбласть методического минимума:")

print(
    f"C2 ≈ "
    f"{overview_minimum['C2']:.3f}"
)


# ============================================================
# 13. ПРЕДВАРИТЕЛЬНЫЙ ПОИСК ГРАНИЦЫ psi >= psi_target
#
# Здесь dt=0.10.
#
# По предыдущему обзорному поиску для варианта 4
# требуемая область находится около C2=5.8...5.9.
# ============================================================

print("\n")
print("=" * 80)
print("ПРЕДВАРИТЕЛЬНЫЙ ПОИСК ПРИ psi_возм >= psi_зад")
print("=" * 80)


preliminary_rows = []


for C2_test in np.arange(
        5.70,
        5.921,
        0.01):

    (
        best_method,
        best_required,
        _
    ) = search_on_curve(
        C2_test,
        points=60,
        t_end=1800.0,
        dt=0.10
    )


    if best_method is None:
        continue


    print(
        f"C2={C2_test:6.3f}   "
        f"I2={best_method['I2']:9.3f}   "
        f"psi={best_method['psi']:.6f}",
        end=""
    )


    if best_required is not None:

        preliminary_rows.append(
            best_required
        )

        print(
            "   ДОПУСТИМА"
        )

    else:

        print(
            "   --"
        )


if len(preliminary_rows) == 0:

    raise RuntimeError(
        "Не найдена область, "
        "где psi_возм >= psi_зад."
    )


preliminary_df = pd.DataFrame(
    preliminary_rows
)


preliminary_optimum = (
    preliminary_df
    .loc[
        preliminary_df[
            "I2"
        ].idxmin()
    ]
    .to_dict()
)


C2_preliminary = float(
    preliminary_optimum["C2"]
)


print("\nПредварительная допустимая настройка:")

print(
    f"C2 = "
    f"{C2_preliminary:.4f}"
)

print(
    f"psi = "
    f"{preliminary_optimum['psi']:.6f}"
)

print(
    f"I2 = "
    f"{preliminary_optimum['I2']:.4f}"
)


# ============================================================
# 14. ТОЧНОЕ МИКРОУТОЧНЕНИЕ
#
# Все точки здесь считаются ОДИНАКОВО:
#
# dt = 0.05
#
# После этого именно эта выборка используется
# и для выбора настройки, и для графиков.
# ============================================================

print("\n")
print("=" * 80)
print("ТОЧНОЕ МИКРОУТОЧНЕНИЕ dt=0.05")
print("=" * 80)


C2_micro_min = max(
    0.0,
    C2_preliminary - 0.025
)

C2_micro_max = (
    C2_preliminary
    +
    0.025
)


micro_C2_values = np.arange(
    C2_micro_min,
    C2_micro_max + 0.0001,
    0.0025
)


micro_rows = []


for C2_test in micro_C2_values:

    (
        best_method,
        _,
        _
    ) = search_on_curve(
        C2_test,
        points=80,
        t_end=1800.0,
        dt=0.05
    )


    if best_method is None:
        continue


    micro_rows.append(
        best_method
    )


    status = (
        "ДОПУСТИМА"
        if (
            np.isfinite(
                best_method["psi"]
            )
            and
            best_method["psi"]
            >=
            psi_target
        )
        else "--"
    )


    print(
        f"C2={best_method['C2']:7.4f}   "
        f"C0={best_method['C0']:.9f}   "
        f"C1={best_method['C1']:.9f}   "
        f"I2={best_method['I2']:9.3f}   "
        f"psi={best_method['psi']:.6f}   "
        f"{status}"
    )


if len(micro_rows) == 0:

    raise RuntimeError(
        "Микроуточнение не дало результатов."
    )


micro_df = pd.DataFrame(
    micro_rows
)


# ============================================================
# 15. ВЫБОР ДОПУСТИМЫХ ТОЧЕК
#
# Условие:
#
# psi_возм >= psi_target
# ============================================================

valid_micro_df = micro_df[
    np.isfinite(
        micro_df["psi"]
    )
    &
    (
        micro_df["psi"]
        >=
        psi_target
    )
].copy()


if len(valid_micro_df) == 0:

    raise RuntimeError(
        "После точного расчета "
        "нет точки с psi_возм >= psi_зад."
    )


# Среди допустимых выбираем минимальный I2

best_index = (
    valid_micro_df["I2"]
    .idxmin()
)


final_optimum = (
    valid_micro_df
    .loc[
        best_index
    ]
    .to_dict()
)


# ============================================================
# 16. ОКОНЧАТЕЛЬНЫЕ НАСТРОЙКИ
# ============================================================

C0 = float(
    final_optimum["C0"]
)

C1 = float(
    final_optimum["C1"]
)

C2 = float(
    final_optimum["C2"]
)

w_opt = float(
    final_optimum["omega"]
)


# Промышленные параметры

Kp = C1

Ti = (
    C1 / C0
)

Td = (
    C2 / C1
)


print("\n")
print("=" * 80)
print("ОКОНЧАТЕЛЬНЫЕ НАСТРОЙКИ")
print("=" * 80)

print(
    "Критерий выбора:"
)

print(
    "минимум I2 среди настроек, "
    "удовлетворяющих "
    "psi_возм >= psi_зад"
)

print(
    f"\nC0 = {C0:.10f}"
)

print(
    f"C1 = {C1:.10f}"
)

print(
    f"C2 = {C2:.10f}"
)

print(
    f"omega_p = {w_opt:.10f}"
)


print(
    "\nПередаточная функция "
    "ПИД-регулятора:"
)

print(
    f"R(s) = "
    f"{C1:.8f}"
    f" + {C0:.8f}/s"
    f" + {C2:.8f}s"
)


print(
    "\nПромышленные параметры:"
)

print(
    f"Kp = {Kp:.8f}"
)

print(
    f"Ti = {Ti:.8f}"
)

print(
    f"Td = {Td:.8f}"
)


# ============================================================
# 17. ПРОВЕРКА УСЛОВИЯ РКЧХ
#
# Wоб(m,j*omega)*R(m,j*omega) = -1 + j0
# ============================================================

p_opt = (
    -m + 1j
) * w_opt


W_opt = (
    K
    /
    (
        T2 * p_opt**2
        +
        T1 * p_opt
        +
        1.0
    )
    *
    np.exp(
        -tau * p_opt
    )
)


R_opt = (
    C1
    +
    C0 / p_opt
    +
    C2 * p_opt
)


rkch = (
    W_opt
    *
    R_opt
)


rkch_error = abs(
    rkch
    +
    1.0
)


print("\n")
print("=" * 80)
print("ПРОВЕРКА УСЛОВИЯ РКЧХ")
print("=" * 80)

print(
    f"Wоб*R = "
    f"{rkch.real:.12f} "
    f"+ j({rkch.imag:.12f})"
)

print(
    f"|Wоб*R + 1| = "
    f"{rkch_error:.3e}"
)


# ============================================================
# 18. ФИНАЛЬНОЕ МОДЕЛИРОВАНИЕ
#
# Оба переходных процесса рассчитываются с dt=0.05.
# ============================================================

print(
    "\nФинальное моделирование..."
)


set_result = simulate_system(
    C0,
    C1,
    C2,
    mode="setpoint",
    t_end=3500.0,
    dt=0.05
)


dist_result = simulate_system(
    C0,
    C1,
    C2,
    mode="disturbance",
    t_end=3500.0,
    dt=0.05
)


if (
    set_result is None
    or
    dist_result is None
):

    raise RuntimeError(
        "Ошибка финального моделирования."
    )


(
    t_set,
    y_set,
    u_set
) = set_result


(
    t_dist,
    y_dist,
    u_dist
) = dist_result


# ============================================================
# 19. ПОКАЗАТЕЛИ ПО УПРАВЛЯЮЩЕМУ ВОЗДЕЙСТВИЮ
# ============================================================

(
    psi_set,
    A1_set,
    A3_set,
    peaks_set
) = damping_degree(
    t_set,
    y_set,
    1.0
)


Tpp_set = settling_time(
    t_set,
    y_set,
    1.0
)


Ymax_set = float(
    np.max(
        y_set
    )
)


overshoot = max(
    0.0,
    (
        Ymax_set
        -
        1.0
    )
    *
    100.0
)


static_error_set = abs(
    y_set[-1]
    -
    1.0
)


I2_set = calculate_I2(
    t_set,
    1.0 - y_set,
    Tpp_set
)


# ============================================================
# 20. ПОКАЗАТЕЛИ ПО ВОЗМУЩЕНИЮ
# ============================================================

(
    psi_dist,
    A1_dist,
    A3_dist,
    peaks_dist
) = damping_degree(
    t_dist,
    y_dist,
    0.0
)


Tpp_dist = settling_time(
    t_dist,
    y_dist,
    0.0
)


Ydyn = float(
    np.max(
        np.abs(
            y_dist
        )
    )
)


static_error_dist = abs(
    y_dist[-1]
)


I2_dist = calculate_I2(
    t_dist,
    y_dist,
    Tpp_dist
)


# ============================================================
# 21. ПРОВЕРКА A1, A3 И psi
# ============================================================

print("\n")
print("=" * 80)
print("ПРОВЕРКА СТЕПЕНИ ЗАТУХАНИЯ")
print("=" * 80)


print(
    "\nУправляющее воздействие:"
)

print(
    f"A1 = {A1_set:.8f}"
)

print(
    f"A3 = {A3_set:.8f}"
)

print(
    f"psi = "
    f"(A1-A3)/A1 = "
    f"{psi_set:.8f}"
)


print(
    "\nВозмущающее воздействие:"
)

print(
    f"A1 = {A1_dist:.8f}"
)

print(
    f"A3 = {A3_dist:.8f}"
)

print(
    f"psi = "
    f"(A1-A3)/A1 = "
    f"{psi_dist:.8f}"
)


# ============================================================
# 22. ТАБЛИЦА ПОКАЗАТЕЛЕЙ КАЧЕСТВА
# ============================================================

quality = pd.DataFrame({

    "Показатель": [

        "Время переходного процесса",

        "Динамическая ошибка регулирования",

        "Перерегулирование, %",

        "Степень затухания",

        "Статическая ошибка регулирования",

        "Интегральный квадратичный критерий I2"
    ],

    "Управляющее воздействие": [

        Tpp_set,

        np.nan,

        overshoot,

        psi_set,

        static_error_set,

        I2_set
    ],

    "Возмущающее воздействие": [

        Tpp_dist,

        Ydyn,

        np.nan,

        psi_dist,

        static_error_dist,

        I2_dist
    ]
})


print("\n")
print("=" * 95)
print("ПОКАЗАТЕЛИ КАЧЕСТВА")
print("=" * 95)

print(
    quality.to_string(
        index=False
    )
)


# ============================================================
# 23. ОБОСНОВАНИЕ ВЫБОРА C2
# ============================================================

print("\n")
print("=" * 80)
print("ОБОСНОВАНИЕ ВЫБОРА C2")
print("=" * 80)


print(
    "Оптимальная точка выбирается "
    "по минимуму I2 среди точек, "
    "для которых psi_возм >= psi_зад."
)


print(
    f"\nВыбрано:"
)

print(
    f"C2 = {C2:.4f}"
)

print(
    f"I2 = {I2_dist:.6f}"
)

print(
    f"psi_возм = {psi_dist:.6f}"
)


# Следующая исследованная точка справа

next_points = (
    micro_df[
        micro_df["C2"]
        >
        C2
    ]
    .sort_values(
        "C2"
    )
)


if len(
    next_points
) > 0:

    next_row = (
        next_points.iloc[0]
    )

    print(
        "\nСледующая точка "
        "при увеличении C2:"
    )

    print(
        f"C2 = "
        f"{next_row['C2']:.4f}"
    )

    print(
        f"I2 = "
        f"{next_row['I2']:.6f}"
    )

    print(
        f"psi_возм = "
        f"{next_row['psi']:.6f}"
    )

    if (
        next_row["psi"]
        <
        psi_target
    ):

        print(
            "Эта точка не удовлетворяет "
            "условию "
            "psi_возм >= psi_зад."
        )


# ============================================================
# 24. ГРАФИК КРС
# ============================================================

plt.figure(
    figsize=(10, 7)
)


for C2_test in [
    0,
    2,
    4,
    6,
    8
]:

    (
        w_curve,
        C0_curve,
        C1_curve
    ) = first_positive_segment(
        C2_test,
        n=8000
    )

    if len(
        w_curve
    ) == 0:

        continue


    display = (
        (C0_curve >= 0.0)
        &
        (C0_curve <= 0.03)
        &
        (C1_curve >= 0.0)
        &
        (C1_curve <= 0.42)
    )


    plt.plot(
        np.where(
            display,
            C1_curve,
            np.nan
        ),
        np.where(
            display,
            C0_curve,
            np.nan
        ),
        linewidth=1.7,
        label=f"C2 = {C2_test}"
    )


# ------------------------------------------------------------
# Оптимальная кривая
# ------------------------------------------------------------

(
    w_opt_curve,
    C0_opt_curve,
    C1_opt_curve
) = first_positive_segment(
    C2,
    n=10000
)


if len(
    w_opt_curve
) > 0:

    display = (
        (C0_opt_curve >= 0.0)
        &
        (C0_opt_curve <= 0.03)
        &
        (C1_opt_curve >= 0.0)
        &
        (C1_opt_curve <= 0.42)
    )


    plt.plot(
        np.where(
            display,
            C1_opt_curve,
            np.nan
        ),
        np.where(
            display,
            C0_opt_curve,
            np.nan
        ),
        color="black",
        linestyle="--",
        linewidth=2.3,
        label=f"C2опт = {C2:.4f}"
    )


# ------------------------------------------------------------
# Оптимальная точка
# ------------------------------------------------------------

plt.scatter(
    [C1],
    [C0],
    color="red",
    s=120,
    zorder=20,
    label="Оптимальная допустимая точка"
)


plt.annotate(
    f"C2={C2:.4f}\n"
    f"C1={C1:.4f}\n"
    f"C0={C0:.5f}",
    (
        C1,
        C0
    ),
    xytext=(
        30,
        35
    ),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="->",
        color="black"
    )
)


plt.xlabel(
    "C1"
)

plt.ylabel(
    "C0"
)


plt.title(
    "Кривые равной степени колебательности\n"
    f"Вариант 4, ψ={psi_target}, "
    f"m={m:.4f}"
)


plt.xlim(
    0.0,
    0.42
)

plt.ylim(
    0.0,
    0.03
)


plt.grid(True)

plt.legend()

plt.tight_layout()


plt.savefig(
    "01_KRS.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 25. ГРАФИК I2(C2)
#
# ВАЖНО:
#
# используются только результаты точного микроуточнения
# с одинаковым dt=0.05.
# ============================================================

micro_df = (
    micro_df
    .sort_values(
        "C2"
    )
    .reset_index(
        drop=True
    )
)


valid_mask = (
    np.isfinite(
        micro_df["psi"]
    )
    &
    (
        micro_df["psi"]
        >=
        psi_target
    )
)


plt.figure(
    figsize=(9, 6)
)


# Вся зависимость

plt.plot(
    micro_df["C2"],
    micro_df["I2"],
    "o-",
    color="steelblue",
    linewidth=2,
    markersize=5,
    label="I2(C2)"
)


# Допустимые точки

plt.scatter(
    micro_df.loc[
        valid_mask,
        "C2"
    ],
    micro_df.loc[
        valid_mask,
        "I2"
    ],
    color="green",
    s=55,
    zorder=10,
    label="ψвозм ≥ ψзад"
)


# Недопустимые точки

plt.scatter(
    micro_df.loc[
        ~valid_mask,
        "C2"
    ],
    micro_df.loc[
        ~valid_mask,
        "I2"
    ],
    color="gray",
    s=55,
    zorder=10,
    label="ψвозм < ψзад"
)


# Выбранный оптимум

plt.scatter(
    [C2],
    [I2_dist],
    color="red",
    s=150,
    zorder=20,
    label="Оптимальная допустимая точка"
)


plt.annotate(
    f"C2={C2:.4f}\n"
    f"I2={I2_dist:.2f}\n"
    f"ψ={psi_dist:.4f}",
    (
        C2,
        I2_dist
    ),
    xytext=(
        -125,
        45
    ),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="->",
        color="black"
    )
)


plt.xlabel(
    "C2"
)

plt.ylabel(
    "I2"
)


plt.title(
    "Выбор оптимального параметра C2\n"
    f"при ψвозм ≥ {psi_target}"
)


plt.grid(True)

plt.legend()

plt.tight_layout()


plt.savefig(
    "02_I2_C2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 26. ГРАФИК psi(C2)
#
# Все точки также рассчитаны с dt=0.05.
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.plot(
    micro_df["C2"],
    micro_df["psi"],
    "o-",
    color="steelblue",
    linewidth=2,
    markersize=5,
    label="ψвозм(C2)"
)


plt.axhline(
    psi_target,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"ψзад = {psi_target}"
)


plt.scatter(
    [C2],
    [psi_dist],
    color="black",
    s=120,
    zorder=20,
    label="Оптимальная допустимая точка"
)


plt.annotate(
    f"C2={C2:.4f}\n"
    f"ψ={psi_dist:.6f}",
    (
        C2,
        psi_dist
    ),
    xytext=(
        -120,
        35
    ),
    textcoords="offset points",
    arrowprops=dict(
        arrowstyle="->",
        color="black"
    )
)


plt.xlabel(
    "C2"
)

plt.ylabel(
    "ψ"
)


plt.title(
    "Степень затухания "
    "по возмущающему воздействию"
)


plt.grid(True)

plt.legend()

plt.tight_layout()


plt.savefig(
    "03_psi_C2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 27. ПЕРЕХОДНЫЙ ПРОЦЕСС ПО УПРАВЛЯЮЩЕМУ ВОЗДЕЙСТВИЮ
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.plot(
    t_set,
    y_set,
    linewidth=2,
    label="Y(t)"
)


plt.axhline(
    1.0,
    color="black",
    linestyle="--",
    linewidth=1,
    label="Yуст = 1"
)


for j, index in enumerate(
        peaks_set
    ):

    plt.scatter(
        t_set[index],
        y_set[index],
        color="red",
        s=70,
        zorder=10
    )

    plt.annotate(
        "A1"
        if j == 0
        else "A3",
        (
            t_set[index],
            y_set[index]
        ),
        xytext=(
            6,
            8
        ),
        textcoords="offset points"
    )


plt.xlabel(
    "t, ед. вр."
)

plt.ylabel(
    "Y(t)"
)


plt.title(
    "Переходный процесс "
    "по управляющему воздействию\n"
    "Вариант 4, ПИД-регулятор"
)


plt.grid(True)

plt.legend()

plt.tight_layout()


plt.savefig(
    "04_setpoint_response.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 28. ПЕРЕХОДНЫЙ ПРОЦЕСС ПО ВОЗМУЩАЮЩЕМУ ВОЗДЕЙСТВИЮ
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.plot(
    t_dist,
    y_dist,
    linewidth=2,
    label="Y(t)"
)


plt.axhline(
    0.0,
    color="black",
    linestyle="--",
    linewidth=1,
    label="Yуст = 0"
)


for j, index in enumerate(
        peaks_dist
    ):

    plt.scatter(
        t_dist[index],
        y_dist[index],
        color="red",
        s=70,
        zorder=10
    )

    plt.annotate(
        "A1"
        if j == 0
        else "A3",
        (
            t_dist[index],
            y_dist[index]
        ),
        xytext=(
            6,
            8
        ),
        textcoords="offset points"
    )


plt.xlabel(
    "t, ед. вр."
)

plt.ylabel(
    "Y(t)"
)


plt.title(
    "Переходный процесс "
    "по возмущающему воздействию\n"
    "Вариант 4, ПИД-регулятор"
)


plt.grid(True)

plt.legend()

plt.tight_layout()


plt.savefig(
    "05_disturbance_response.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 29. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================

quality.to_excel(
    "01_quality_indicators.xlsx",
    index=False
)


micro_df.to_excel(
    "02_C2_search.xlsx",
    index=False
)


responses = pd.DataFrame({

    "t":
        t_set,

    "Y управляющее":
        y_set,

    "U управляющее":
        u_set,

    "Y возмущающее":
        y_dist,

    "U возмущающее":
        u_dist
})


responses.to_excel(
    "03_transient_responses.xlsx",
    index=False
)


summary = pd.DataFrame({

    "Параметр": [

        "T2",

        "T1",

        "tau",

        "k",

        "psi заданная",

        "m",

        "C0",

        "C1",

        "C2",

        "omega_p",

        "Kp",

        "Ti",

        "Td",

        "psi управляющее",

        "psi возмущающее",

        "A1 управляющее",

        "A3 управляющее",

        "A1 возмущающее",

        "A3 возмущающее",

        "Tпп управляющее",

        "Tпп возмущающее",

        "Перерегулирование, %",

        "Yдин возмущающее",

        "I2 управляющее",

        "I2 возмущающее",

        "Статическая ошибка управляющее",

        "Статическая ошибка возмущающее",

        "Ошибка условия РКЧХ"
    ],

    "Значение": [

        T2,

        T1,

        tau,

        K,

        psi_target,

        m,

        C0,

        C1,

        C2,

        w_opt,

        Kp,

        Ti,

        Td,

        psi_set,

        psi_dist,

        A1_set,

        A3_set,

        A1_dist,

        A3_dist,

        Tpp_set,

        Tpp_dist,

        overshoot,

        Ydyn,

        I2_set,

        I2_dist,

        static_error_set,

        static_error_dist,

        rkch_error
    ]
})


summary.to_excel(
    "04_summary.xlsx",
    index=False
)


# ============================================================
# 30. ИТОГОВЫЙ ВЫВОД
# ============================================================

print("\n")
print("=" * 80)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
print("=" * 80)


print(
    "\nОбъект:"
)

print(
    f"Wоб(s) = "
    f"{K}/"
    f"({T2}s^2 + {T1}s + 1)"
    f"*exp(-{tau}s)"
)


print(
    f"\npsi_зад = "
    f"{psi_target:.6f}"
)

print(
    f"m = "
    f"{m:.9f}"
)


print(
    "\nОптимальная допустимая настройка:"
)

print(
    f"C0 = "
    f"{C0:.10f}"
)

print(
    f"C1 = "
    f"{C1:.10f}"
)

print(
    f"C2 = "
    f"{C2:.10f}"
)

print(
    f"omega_p = "
    f"{w_opt:.10f}"
)


print(
    "\nРегулятор:"
)

print(
    f"R(s) = "
    f"{C1:.8f}"
    f" + {C0:.8f}/s"
    f" + {C2:.8f}s"
)


print(
    "\nПромышленные параметры:"
)

print(
    f"Kp = "
    f"{Kp:.8f}"
)

print(
    f"Ti = "
    f"{Ti:.8f}"
)

print(
    f"Td = "
    f"{Td:.8f}"
)


print(
    "\nУправляющее воздействие:"
)

print(
    f"Tпп = "
    f"{Tpp_set:.3f}"
)

print(
    f"Перерегулирование = "
    f"{overshoot:.3f}%"
)

print(
    f"A1 = "
    f"{A1_set:.6f}"
)

print(
    f"A3 = "
    f"{A3_set:.6f}"
)

print(
    f"psi = "
    f"{psi_set:.6f}"
)

print(
    f"I2 = "
    f"{I2_set:.6f}"
)

print(
    f"Статическая ошибка = "
    f"{static_error_set:.3e}"
)


print(
    "\nВозмущающее воздействие:"
)

print(
    f"Tпп = "
    f"{Tpp_dist:.3f}"
)

print(
    f"Yдин = "
    f"{Ydyn:.6f}"
)

print(
    f"A1 = "
    f"{A1_dist:.6f}"
)

print(
    f"A3 = "
    f"{A3_dist:.6f}"
)

print(
    f"psi = "
    f"{psi_dist:.6f}"
)

print(
    f"I2 = "
    f"{I2_dist:.6f}"
)

print(
    f"Статическая ошибка = "
    f"{static_error_dist:.3e}"
)


print(
    "\nПроверка РКЧХ:"
)

print(
    f"Wоб*R = "
    f"{rkch.real:.12f} "
    f"+ j({rkch.imag:.12f})"
)

print(
    f"|Wоб*R + 1| = "
    f"{rkch_error:.3e}"
)


print(
    "\nПроверка задания:"
)


if (
    np.isfinite(
        psi_dist
    )
    and
    psi_dist
    >=
    psi_target
):

    print(
        "По возмущающему воздействию "
        "заданная степень затухания "
        "обеспечена."
    )

else:

    print(
        "По возмущающему воздействию "
        "заданная степень затухания "
        "НЕ обеспечена."
    )


if (
    np.isfinite(
        psi_set
    )
    and
    psi_set
    >=
    psi_target
):

    print(
        "По управляющему воздействию "
        "заданная степень затухания "
        "обеспечена."
    )

else:

    print(
        "По управляющему воздействию "
        "измеренная степень затухания "
        "ниже заданной."
    )


print(
    "\nСозданы файлы:"
)

print(
    "01_KRS.png"
)

print(
    "02_I2_C2.png"
)

print(
    "03_psi_C2.png"
)

print(
    "04_setpoint_response.png"
)

print(
    "05_disturbance_response.png"
)

print(
    "01_quality_indicators.xlsx"
)

print(
    "02_C2_search.xlsx"
)

print(
    "03_transient_responses.xlsx"
)

print(
    "04_summary.xlsx"
)


print("=" * 80)
