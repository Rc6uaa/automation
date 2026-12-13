# -*- coding: utf-8 -*-

"""
ПРАКТИЧЕСКАЯ РАБОТА №7

Расчет настроечных параметров автоматических регуляторов
методом незатухающих колебаний (Циглера–Никольса)

Вариант 4
Регулятор: ПИ

Исходный объект:

W(s) = 22.9 / (1712*s^2 + 126.4*s + 1) * exp(-30*s)

Этапы:
1. Исходный объект.
2. ПИ по РКЧХ при psi = 0.75.
3. Переходные процессы РКЧХ.
4. Определение C1кр и Tкр.
5. Расчет ПИ по Циглеру–Никольсу.
6. Переходные процессы.
7. Сравнение результатов.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.optimize import brentq


# ============================================================
# 1. ИСХОДНЫЕ ДАННЫЕ
# ============================================================

T2 = 1712.0
T1 = 126.4
TAU = 30.0
K = 22.9

PSI_TARGET = 0.75

M = (
    -np.log(1.0 - PSI_TARGET)
    /
    (2.0 * np.pi)
)


# ============================================================
# 2. ЧИСЛЕННЫЕ ПАРАМЕТРЫ
# ============================================================

DT_SEARCH = 0.20
DT_FINAL = 0.05

T_END_SEARCH = 2500.0
T_END_FINAL = 3500.0

KRS_W_MIN = 1e-5
KRS_W_MAX = 0.08
KRS_GRID = 10000

PEAK_THRESHOLD = 0.001


OUTPUT_DIR = Path(
    "lab7_variant4_results"
)

OUTPUT_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# 3. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def trapz(y, x):

    if hasattr(
        np,
        "trapezoid"
    ):

        return np.trapezoid(
            y,
            x
        )

    return np.trapz(
        y,
        x
    )


def header(text):

    print(
        "\n"
        +
        "=" * 86
    )

    print(text)

    print(
        "=" * 86
    )


# ============================================================
# 4. ПЕРЕДАТОЧНАЯ ФУНКЦИЯ ОБЪЕКТА
# ============================================================

def W_object(s):

    return (
        K
        /
        (
            T2 * s**2
            +
            T1 * s
            +
            1.0
        )
        *
        np.exp(
            -TAU * s
        )
    )


# ============================================================
# 5. РАСШИРЕННАЯ ЧАСТОТНАЯ ХАРАКТЕРИСТИКА
#
# s = (-m+j)*omega
# ============================================================

def W_extended(omega):

    s = (
        -M + 1j
    ) * np.asarray(
        omega,
        dtype=float
    )

    return W_object(s)


# ============================================================
# 6. ПИ ПО РКЧХ
#
# Формула (7)
# ============================================================

def pi_rkch_parameters(
        omega):

    W_inv = (
        1.0
        /
        W_extended(omega)
    )

    C0 = (
        omega
        *
        (1.0 + M**2)
        *
        np.imag(W_inv)
    )

    C1 = (
        -np.real(W_inv)
        +
        M
        *
        np.imag(W_inv)
    )

    return (
        float(C0),
        float(C1)
    )


# ============================================================
# 7. КРС ПИ-РЕГУЛЯТОРА
# ============================================================

def pi_krs_curve():

    omega = np.linspace(
        KRS_W_MIN,
        KRS_W_MAX,
        KRS_GRID
    )

    W_inv = (
        1.0
        /
        W_extended(omega)
    )

    C0 = (
        omega
        *
        (1.0 + M**2)
        *
        np.imag(W_inv)
    )

    C1 = (
        -np.real(W_inv)
        +
        M
        *
        np.imag(W_inv)
    )

    return (
        omega,
        C0,
        C1
    )


# ============================================================
# 8. ПЕРВЫЙ ПОЛОЖИТЕЛЬНЫЙ ВИТОК
# ============================================================

def first_positive_segment():

    (
        omega,
        C0,
        C1
    ) = pi_krs_curve()

    valid = (
        np.isfinite(C0)
        &
        np.isfinite(C1)
        &
        (C0 >= 0)
        &
        (C1 >= 0)
    )

    indices = np.flatnonzero(
        valid
    )

    if len(indices) == 0:

        raise RuntimeError(
            "Положительный участок КРС не найден."
        )

    breaks = (
        np.flatnonzero(
            np.diff(indices) > 1
        )
        +
        1
    )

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

    raise RuntimeError(
        "Первый положительный виток КРС не найден."
    )


# ============================================================
# 9. МОДЕЛИРОВАНИЕ ЗАМКНУТОЙ СИСТЕМЫ
#
# PI:
#
# u = C1*e + C0*Integral(e)
# ============================================================

def simulate_closed_loop(
        C0,
        C1,
        mode,
        t_end,
        dt):

    if mode not in (
        "setpoint",
        "disturbance"
    ):

        raise ValueError(
            "Неверный mode."
        )


    delay_steps = int(
        round(
            TAU / dt
        )
    )


    if abs(
        delay_steps * dt
        -
        TAU
    ) > 1e-10:

        raise ValueError(
            "TAU/dt должно быть целым."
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


    y = np.zeros(n)

    dy = np.zeros(n)

    integral_error = np.zeros(n)

    u = np.zeros(n)

    q = np.zeros(n)


    if mode == "setpoint":

        reference = 1.0
        disturbance = 0.0

    else:

        reference = 0.0
        disturbance = 1.0


    for i in range(
        n - 1
    ):

        e = (
            reference
            -
            y[i]
        )


        u[i] = (
            C1 * e
            +
            C0
            *
            integral_error[i]
        )


        q[i] = (
            u[i]
            +
            disturbance
        )


        j = (
            i
            -
            delay_steps
        )


        q_delay = (
            q[j]
            if j >= 0
            else 0.0
        )


        acceleration = (
            K * q_delay
            -
            T1 * dy[i]
            -
            y[i]
        ) / T2


        dy[i + 1] = (
            dy[i]
            +
            acceleration
            *
            dt
        )


        y[i + 1] = (
            y[i]
            +
            dy[i + 1]
            *
            dt
        )


        integral_error[i + 1] = (
            integral_error[i]
            +
            e * dt
        )


        if (
            not np.isfinite(
                y[i + 1]
            )
            or
            abs(
                y[i + 1]
            ) > 1e5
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
        C0
        *
        integral_error[-1]
    )


    return (
        t,
        y,
        u
    )


# ============================================================
# 10. СТЕПЕНЬ ЗАТУХАНИЯ
#
# psi = (A1-A3)/A1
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
        PEAK_THRESHOLD
        *
        scale
    )


    pos, _ = find_peaks(
        deviation,
        prominence=prominence
    )


    neg, _ = find_peaks(
        -deviation,
        prominence=prominence
    )


    positive = [
        int(i)
        for i in pos
        if (
            deviation[i]
            >
            PEAK_THRESHOLD
            *
            scale
        )
    ]


    negative = [
        int(i)
        for i in neg
        if (
            -deviation[i]
            >
            PEAK_THRESHOLD
            *
            scale
        )
    ]


    candidates = []


    if len(
        positive
    ) >= 2:

        i1 = positive[0]

        i3 = positive[1]

        A1 = float(
            deviation[i1]
        )

        A3 = float(
            deviation[i3]
        )

        if A1 > 0:

            psi = (
                A1
                -
                A3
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


    if len(
        negative
    ) >= 2:

        i1 = negative[0]

        i3 = negative[1]


        A1 = float(
            -deviation[i1]
        )

        A3 = float(
            -deviation[i3]
        )


        if A1 > 0:

            psi = (
                A1
                -
                A3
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


    if not candidates:

        return (
            np.nan,
            np.nan,
            np.nan,
            []
        )


    candidates.sort(
        key=lambda x:
            x[0]
    )


    (
        _,
        psi,
        A1,
        A3,
        peaks
    ) = candidates[0]


    return (
        float(psi),
        float(A1),
        float(A3),
        peaks
    )


# ============================================================
# 11. ВРЕМЯ ПЕРЕХОДНОГО ПРОЦЕССА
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


    amplitude = float(
        np.max(
            deviation
        )
    )


    if amplitude < 1e-12:

        return 0.0


    tolerance = (
        0.05
        *
        amplitude
    )


    outside = np.flatnonzero(
        deviation
        >
        tolerance
    )


    if len(
        outside
    ) == 0:

        return 0.0


    last = int(
        outside[-1]
    )


    if last >= len(t) - 1:

        return np.nan


    return float(
        t[
            last + 1
        ]
    )


# ============================================================
# 12. I2
# ============================================================

def calculate_I2(
        t,
        signal,
        Tpp):

    if not np.isfinite(
        Tpp
    ):

        return np.inf


    mask = (
        t <= Tpp
    )


    if (
        np.count_nonzero(
            mask
        )
        <
        2
    ):

        return 0.0


    return float(
        np.trapezoid(
            signal[mask]**2,
            t[mask]
        )
    )


# ============================================================
# 13. ПОКАЗАТЕЛИ КАЧЕСТВА
# ============================================================

def evaluate_quality(
        C0,
        C1):

    set_result = (
        simulate_closed_loop(
            C0,
            C1,
            mode="setpoint",
            t_end=T_END_FINAL,
            dt=DT_FINAL
        )
    )


    dist_result = (
        simulate_closed_loop(
            C0,
            C1,
            mode="disturbance",
            t_end=T_END_FINAL,
            dt=DT_FINAL
        )
    )


    if (
        set_result is None
        or
        dist_result is None
    ):

        return None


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


    # --------------------------------------------------------
    # Управление
    # --------------------------------------------------------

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


    overshoot = max(
        0.0,
        (
            np.max(
                y_set
            )
            -
            1.0
        )
        *
        100.0
    )


    static_set = abs(
        y_set[-1]
        -
        1.0
    )


    I2_set = calculate_I2(
        t_set,
        1.0 - y_set,
        Tpp_set
    )


    # --------------------------------------------------------
    # Возмущение
    # --------------------------------------------------------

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


    static_dist = abs(
        y_dist[-1]
    )


    I2_dist = calculate_I2(
        t_dist,
        y_dist,
        Tpp_dist
    )


    return {

        "setpoint": {

            "t":
                t_set,

            "y":
                y_set,

            "u":
                u_set,

            "Tpp":
                Tpp_set,

            "overshoot":
                overshoot,

            "psi":
                psi_set,

            "A1":
                A1_set,

            "A3":
                A3_set,

            "peaks":
                peaks_set,

            "static_error":
                static_set,

            "I2":
                I2_set
        },


        "disturbance": {

            "t":
                t_dist,

            "y":
                y_dist,

            "u":
                u_dist,

            "Tpp":
                Tpp_dist,

            "Ydyn":
                Ydyn,

            "psi":
                psi_dist,

            "A1":
                A1_dist,

            "A3":
                A3_dist,

            "peaks":
                peaks_dist,

            "static_error":
                static_dist,

            "I2":
                I2_dist
        }
    }


# ============================================================
# 14. ПОИСК ПИ ПО РКЧХ
#
# Минимум I2 по возмущению на первом витке КРС.
# ============================================================

def optimize_rkch():

    (
        omega,
        C0_curve,
        C1_curve
    ) = first_positive_segment()


    indices = np.unique(
        np.linspace(
            1,
            len(omega) - 2,
            150
        ).astype(int)
    )


    rows = []


    for index in indices:

        C0 = float(
            C0_curve[index]
        )

        C1 = float(
            C1_curve[index]
        )


        if (
            C0 <= 0
            or
            C1 <= 0
            or
            C0 > 0.1
            or
            C1 > 5
        ):

            continue


        result = simulate_closed_loop(
            C0,
            C1,
            mode="disturbance",
            t_end=T_END_SEARCH,
            dt=DT_SEARCH
        )


        if result is None:

            continue


        (
            t,
            y,
            _
        ) = result


        Tpp = settling_time(
            t,
            y,
            0
        )


        if not np.isfinite(
            Tpp
        ):

            continue


        I2 = calculate_I2(
            t,
            y,
            Tpp
        )


        if not np.isfinite(
            I2
        ):

            continue


        rows.append({

            "omega":
                float(
                    omega[
                        index
                    ]
                ),

            "C0":
                C0,

            "C1":
                C1,

            "I2":
                I2
        })


    if not rows:

        raise RuntimeError(
            "РКЧХ: допустимые точки не найдены."
        )


    df = pd.DataFrame(
        rows
    )


    preliminary = (
        df
        .loc[
            df[
                "I2"
            ].idxmin()
        ]
        .to_dict()
    )


    # --------------------------------------------------------
    # Локальное уточнение по omega
    # --------------------------------------------------------

    w0 = preliminary[
        "omega"
    ]


    omega_local = np.linspace(
        0.94 * w0,
        1.06 * w0,
        100
    )


    local_rows = []


    for omega_test in omega_local:

        (
            C0,
            C1
        ) = pi_rkch_parameters(
            omega_test
        )


        if (
            C0 <= 0
            or
            C1 <= 0
        ):

            continue


        result = simulate_closed_loop(
            C0,
            C1,
            mode="disturbance",
            t_end=3000,
            dt=0.10
        )


        if result is None:

            continue


        t, y, _ = result


        Tpp = settling_time(
            t,
            y,
            0
        )


        if not np.isfinite(
            Tpp
        ):

            continue


        I2 = calculate_I2(
            t,
            y,
            Tpp
        )


        local_rows.append({

            "omega":
                omega_test,

            "C0":
                C0,

            "C1":
                C1,

            "I2":
                I2
        })


    local_df = pd.DataFrame(
        local_rows
    )


    best = (
        local_df
        .loc[
            local_df[
                "I2"
            ].idxmin()
        ]
        .to_dict()
    )


    return (
        df,
        local_df,
        best
    )


# ============================================================
# 15. ПРОВЕРКА УСЛОВИЯ РКЧХ
# ============================================================

def check_rkch(
        C0,
        C1,
        omega):

    s = (
        -M + 1j
    ) * omega


    W = W_object(
        s
    )


    R = (
        C1
        +
        C0 / s
    )


    product = (
        W * R
    )


    error = abs(
        product
        +
        1
    )


    return (
        product,
        float(error)
    )


# ============================================================
# 16. КРИТИЧЕСКИЙ КОЭФФИЦИЕНТ П-РЕГУЛЯТОРА
#
# На границе устойчивости:
#
# 1 + Cкр*W(jw) = 0
#
# Поэтому:
#
# Im W(jwкр) = 0
# Re W(jwкр) < 0
#
# Cкр = -1/Re W(jwкр)
# ============================================================

def find_critical_gain():

    # Достаточно широкий диапазон
    # частот для поиска первого пересечения -pi.

    omega_grid = np.linspace(
        1e-5,
        0.5,
        100000
    )


    W = W_object(
        1j
        *
        omega_grid
    )


    imaginary = np.imag(
        W
    )


    roots = []


    for i in range(
        len(omega_grid) - 1
    ):

        if (
            imaginary[i]
            ==
            0
        ):

            w_root = (
                omega_grid[i]
            )


        elif (
            imaginary[i]
            *
            imaginary[i + 1]
            <
            0
        ):

            w_root = brentq(
                lambda w:
                    np.imag(
                        W_object(
                            1j * w
                        )
                    ),
                omega_grid[i],
                omega_grid[i + 1]
            )


        else:

            continue


        W_root = W_object(
            1j
            *
            w_root
        )


        # Нужна отрицательная действительная ось

        if (
            np.real(
                W_root
            )
            <
            0
        ):

            Ccrit = (
                -1.0
                /
                np.real(
                    W_root
                )
            )


            if Ccrit > 0:

                roots.append(
                    (
                        w_root,
                        Ccrit
                    )
                )


    if not roots:

        raise RuntimeError(
            "Критический коэффициент не найден."
        )


    # Для положительного P-регулятора
    # первая потеря устойчивости соответствует
    # минимальному положительному Ccrit.

    roots.sort(
        key=lambda x:
            x[1]
    )


    omega_crit = float(
        roots[0][0]
    )


    C1_crit = float(
        roots[0][1]
    )


    T_crit = (
        2.0
        *
        np.pi
        /
        omega_crit
    )


    return (
        omega_crit,
        C1_crit,
        T_crit,
        roots
    )


# ============================================================
# 17. МОДЕЛИРОВАНИЕ КРИТИЧЕСКИХ КОЛЕБАНИЙ
#
# Используем П-регулятор:
#
# C0 = 0
# C1 = C1кр
# ============================================================

def simulate_critical_oscillations(
        C1_crit):

    return simulate_closed_loop(
        C0=0.0,
        C1=C1_crit,
        mode="disturbance",
        t_end=1800,
        dt=0.05
    )


# ============================================================
# 18. ЦИГЛЕР–НИКОЛС ДЛЯ ПИ
#
# По таблице 14:
#
# C1 = 0.45*C1кр
#
# C0 = 0.54*C1кр/Tкр
#
# Ti = 0.83*Tкр
# ============================================================

def ziegler_nichols_pi(
        C1_crit,
        T_crit):

    C1 = (
        0.45
        *
        C1_crit
    )


    C0 = (
        0.54
        *
        C1_crit
        /
        T_crit
    )


    Kp = C1


    # Для полного внутреннего согласования
    # промышленное Ti считаем именно из
    # полученных C1 и C0.

    Ti_exact = (
        C1
        /
        C0
    )


    Ti_table = (
        0.83
        *
        T_crit
    )


    return {

        "C0":
            C0,

        "C1":
            C1,

        "Kp":
            Kp,

        "Ti":
            Ti_exact,

        "Ti_table":
            Ti_table
    }


# ============================================================
# 19. ГРАФИК КРИТИЧЕСКИХ КОЛЕБАНИЙ
# ============================================================

def plot_critical(
        result,
        C1_crit,
        T_crit):

    t, y, _ = result


    plt.figure(
        figsize=(10, 6)
    )


    plt.plot(
        t,
        y,
        linewidth=2
    )


    plt.axhline(
        0,
        color="black",
        linestyle="--"
    )


    plt.title(
        "Незатухающие колебания "
        "с П-регулятором\n"
        f"C1кр={C1_crit:.6f}, "
        f"Tкр={T_crit:.3f}"
    )


    plt.xlabel(
        "t"
    )

    plt.ylabel(
        "Y(t)"
    )


    plt.grid(True)

    plt.tight_layout()


    plt.savefig(
        OUTPUT_DIR
        /
        "01_critical_oscillations.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 20. ГРАФИК КРС
# ============================================================

def plot_krs(
        best):

    (
        omega,
        C0,
        C1
    ) = first_positive_segment()


    plt.figure(
        figsize=(9, 6)
    )


    plt.plot(
        C1,
        C0,
        linewidth=2,
        label=(
            f"КРС, psi={PSI_TARGET}"
        )
    )


    plt.scatter(
        [
            best[
                "C1"
            ]
        ],
        [
            best[
                "C0"
            ]
        ],
        color="red",
        s=100,
        label="Оптимум РКЧХ"
    )


    plt.xlabel(
        "C1"
    )

    plt.ylabel(
        "C0"
    )


    plt.title(
        "Кривая равной степени колебательности\n"
        "ПИ-регулятор"
    )


    plt.grid(True)

    plt.legend()

    plt.tight_layout()


    plt.savefig(
        OUTPUT_DIR
        /
        "02_RKCH_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 21. ПЕРЕХОДНЫЕ ПРОЦЕССЫ
# ============================================================

def plot_method_quality(
        data,
        title,
        filename):

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9)
    )


    # --------------------------------------------------------
    # Задание
    # --------------------------------------------------------

    axes[0].plot(
        data[
            "setpoint"
        ]["t"],
        data[
            "setpoint"
        ]["y"],
        linewidth=2
    )


    axes[0].axhline(
        1,
        color="black",
        linestyle="--"
    )


    axes[0].set_title(
        title
        +
        ": управляющее воздействие"
    )


    axes[0].set_xlabel(
        "t"
    )

    axes[0].set_ylabel(
        "Y(t)"
    )

    axes[0].grid(True)


    # --------------------------------------------------------
    # Возмущение
    # --------------------------------------------------------

    axes[1].plot(
        data[
            "disturbance"
        ]["t"],
        data[
            "disturbance"
        ]["y"],
        linewidth=2
    )


    axes[1].axhline(
        0,
        color="black",
        linestyle="--"
    )


    axes[1].set_title(
        title
        +
        ": возмущающее воздействие"
    )


    axes[1].set_xlabel(
        "t"
    )

    axes[1].set_ylabel(
        "Y(t)"
    )

    axes[1].grid(True)


    plt.tight_layout()


    plt.savefig(
        OUTPUT_DIR
        /
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 22. СРАВНЕНИЕ
# ============================================================

def plot_comparison(
        rkch,
        zn):

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9)
    )


    axes[0].plot(
        rkch[
            "setpoint"
        ]["t"],
        rkch[
            "setpoint"
        ]["y"],
        linewidth=2,
        label="РКЧХ"
    )


    axes[0].plot(
        zn[
            "setpoint"
        ]["t"],
        zn[
            "setpoint"
        ]["y"],
        "--",
        linewidth=2,
        label="Циглер–Никольс"
    )


    axes[0].axhline(
        1,
        color="black",
        linestyle=":"
    )


    axes[0].set_title(
        "Сравнение по управляющему воздействию"
    )

    axes[0].grid(True)

    axes[0].legend()


    axes[1].plot(
        rkch[
            "disturbance"
        ]["t"],
        rkch[
            "disturbance"
        ]["y"],
        linewidth=2,
        label="РКЧХ"
    )


    axes[1].plot(
        zn[
            "disturbance"
        ]["t"],
        zn[
            "disturbance"
        ]["y"],
        "--",
        linewidth=2,
        label="Циглер–Никольс"
    )


    axes[1].axhline(
        0,
        color="black",
        linestyle=":"
    )


    axes[1].set_title(
        "Сравнение по возмущающему воздействию"
    )

    axes[1].grid(True)

    axes[1].legend()


    plt.tight_layout()


    plt.savefig(
        OUTPUT_DIR
        /
        "05_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 23. MAIN
# ============================================================

def main():

    header(
        "ПРАКТИЧЕСКАЯ РАБОТА №7"
    )


    print(
        "Метод незатухающих колебаний "
        "(Циглера–Никольса)"
    )


    print(
        "Вариант 4"
    )

    print(
        "Регулятор: ПИ"
    )


    print(
        "\nОбъект:"
    )


    print(
        f"W(s) = "
        f"{K}/"
        f"({T2}s^2 + {T1}s + 1)"
        f"*exp(-{TAU}s)"
    )


    print(
        f"\nДля РКЧХ:"
    )

    print(
        f"psi = "
        f"{PSI_TARGET}"
    )

    print(
        f"m = "
        f"{M:.9f}"
    )


    # ========================================================
    # РКЧХ
    # ========================================================

    header(
        "РАСЧЕТ ПИ-РЕГУЛЯТОРА МЕТОДОМ РКЧХ"
    )


    (
        rkch_search,
        rkch_local,
        rkch_best
    ) = optimize_rkch()


    C0_rkch = float(
        rkch_best[
            "C0"
        ]
    )

    C1_rkch = float(
        rkch_best[
            "C1"
        ]
    )

    omega_rkch = float(
        rkch_best[
            "omega"
        ]
    )


    Kp_rkch = C1_rkch

    Ti_rkch = (
        C1_rkch
        /
        C0_rkch
    )


    print(
        f"C0 = "
        f"{C0_rkch:.10f}"
    )

    print(
        f"C1 = "
        f"{C1_rkch:.10f}"
    )

    print(
        f"omega = "
        f"{omega_rkch:.10f}"
    )

    print(
        f"Kp = "
        f"{Kp_rkch:.8f}"
    )

    print(
        f"Ti = "
        f"{Ti_rkch:.8f}"
    )


    (
        rkch_product,
        rkch_error
    ) = check_rkch(
        C0_rkch,
        C1_rkch,
        omega_rkch
    )


    print(
        f"\nW*R = "
        f"{rkch_product.real:.12f} "
        f"+ j({rkch_product.imag:.12f})"
    )


    print(
        f"|W*R+1| = "
        f"{rkch_error:.3e}"
    )


    rkch_quality = (
        evaluate_quality(
            C0_rkch,
            C1_rkch
        )
    )


    # ========================================================
    # КРИТИЧЕСКИЙ РЕЖИМ
    # ========================================================

    header(
        "ОПРЕДЕЛЕНИЕ C1кр И Tкр"
    )


    (
        omega_crit,
        C1_crit,
        T_crit,
        roots
    ) = find_critical_gain()


    print(
        f"omega_кр = "
        f"{omega_crit:.10f}"
    )


    print(
        f"C1кр = "
        f"{C1_crit:.10f}"
    )


    print(
        f"Tкр = "
        f"{T_crit:.6f}"
    )


    critical_result = (
        simulate_critical_oscillations(
            C1_crit
        )
    )


    if critical_result is None:

        raise RuntimeError(
            "Не удалось получить критические колебания."
        )


    # ========================================================
    # ЦИГЛЕР–НИКОЛС
    # ========================================================

    header(
        "РАСЧЕТ ПИ ПО МЕТОДУ ЦИГЛЕРА–НИКОЛСА"
    )


    zn = (
        ziegler_nichols_pi(
            C1_crit,
            T_crit
        )
    )


    C0_zn = float(
        zn[
            "C0"
        ]
    )

    C1_zn = float(
        zn[
            "C1"
        ]
    )


    print(
        "Формулы:"
    )

    print(
        "C1 = 0.45*C1кр"
    )

    print(
        "C0 = 0.54*C1кр/Tкр"
    )


    print(
        f"\nC1 = "
        f"{C1_zn:.10f}"
    )

    print(
        f"C0 = "
        f"{C0_zn:.10f}"
    )


    print(
        f"Kp = "
        f"{zn['Kp']:.10f}"
    )


    print(
        f"Ti = C1/C0 = "
        f"{zn['Ti']:.6f}"
    )


    print(
        f"0.83*Tкр = "
        f"{zn['Ti_table']:.6f}"
    )


    zn_quality = (
        evaluate_quality(
            C0_zn,
            C1_zn
        )
    )


    if zn_quality is None:

        raise RuntimeError(
            "Не удалось промоделировать "
            "настройки Циглера–Никольса."
        )


    # ========================================================
    # СРАВНЕНИЕ
    # ========================================================

    header(
        "СРАВНЕНИЕ РКЧХ И ЦИГЛЕРА–НИКОЛСА"
    )


    comparison = pd.DataFrame({

        "Показатель": [

            "C0",

            "C1",

            "Kp",

            "Ti",

            "Tпп управление",

            "Перерегулирование, %",

            "psi управление",

            "I2 управление",

            "Tпп возмущение",

            "Yдин возмущение",

            "psi возмущение",

            "I2 возмущение",

            "Статическая ошибка управление",

            "Статическая ошибка возмущение"
        ],


        "РКЧХ": [

            C0_rkch,

            C1_rkch,

            Kp_rkch,

            Ti_rkch,

            rkch_quality[
                "setpoint"
            ]["Tpp"],

            rkch_quality[
                "setpoint"
            ]["overshoot"],

            rkch_quality[
                "setpoint"
            ]["psi"],

            rkch_quality[
                "setpoint"
            ]["I2"],

            rkch_quality[
                "disturbance"
            ]["Tpp"],

            rkch_quality[
                "disturbance"
            ]["Ydyn"],

            rkch_quality[
                "disturbance"
            ]["psi"],

            rkch_quality[
                "disturbance"
            ]["I2"],

            rkch_quality[
                "setpoint"
            ]["static_error"],

            rkch_quality[
                "disturbance"
            ]["static_error"]
        ],


        "Циглер–Никольс": [

            C0_zn,

            C1_zn,

            zn[
                "Kp"
            ],

            zn[
                "Ti"
            ],

            zn_quality[
                "setpoint"
            ]["Tpp"],

            zn_quality[
                "setpoint"
            ]["overshoot"],

            zn_quality[
                "setpoint"
            ]["psi"],

            zn_quality[
                "setpoint"
            ]["I2"],

            zn_quality[
                "disturbance"
            ]["Tpp"],

            zn_quality[
                "disturbance"
            ]["Ydyn"],

            zn_quality[
                "disturbance"
            ]["psi"],

            zn_quality[
                "disturbance"
            ]["I2"],

            zn_quality[
                "setpoint"
            ]["static_error"],

            zn_quality[
                "disturbance"
            ]["static_error"]
        ]
    })


    print(
        comparison.to_string(
            index=False
        )
    )


    # ========================================================
    # ГРАФИКИ
    # ========================================================

    plot_critical(
        critical_result,
        C1_crit,
        T_crit
    )


    plot_krs(
        rkch_best
    )


    plot_method_quality(
        rkch_quality,
        "РКЧХ",
        "03_RKCH_responses.png"
    )


    plot_method_quality(
        zn_quality,
        "Циглер–Никольс",
        "04_ZN_responses.png"
    )


    plot_comparison(
        rkch_quality,
        zn_quality
    )


    # ========================================================
    # EXCEL
    # ========================================================

    comparison.to_excel(
        OUTPUT_DIR
        /
        "01_comparison.xlsx",
        index=False
    )


    rkch_local.to_excel(
        OUTPUT_DIR
        /
        "02_RKCH_search.xlsx",
        index=False
    )


    t_crit_signal = (
        critical_result[
            0
        ]
    )


    critical_df = pd.DataFrame({

        "t":
            t_crit_signal,

        "Y critical":
            critical_result[
                1
            ]
    })


    critical_df.to_excel(
        OUTPUT_DIR
        /
        "03_critical_oscillations.xlsx",
        index=False
    )


    responses = pd.DataFrame({

        "t":
            rkch_quality[
                "setpoint"
            ]["t"],

        "RKCH setpoint":
            rkch_quality[
                "setpoint"
            ]["y"],

        "RKCH disturbance":
            rkch_quality[
                "disturbance"
            ]["y"],

        "ZN setpoint":
            zn_quality[
                "setpoint"
            ]["y"],

        "ZN disturbance":
            zn_quality[
                "disturbance"
            ]["y"]
    })


    responses.to_excel(
        OUTPUT_DIR
        /
        "04_responses.xlsx",
        index=False
    )


    # ========================================================
    # ИТОГ
    # ========================================================

    header(
        "ИТОГОВЫЕ РЕЗУЛЬТАТЫ"
    )


    print(
        "\nКритический режим:"
    )


    print(
        f"C1кр = "
        f"{C1_crit:.8f}"
    )


    print(
        f"omega_кр = "
        f"{omega_crit:.8f}"
    )


    print(
        f"Tкр = "
        f"{T_crit:.4f}"
    )


    print(
        "\nРКЧХ:"
    )


    print(
        f"C0 = "
        f"{C0_rkch:.8f}"
    )

    print(
        f"C1 = "
        f"{C1_rkch:.8f}"
    )

    print(
        f"psi управление = "
        f"{rkch_quality['setpoint']['psi']:.6f}"
    )

    print(
        f"psi возмущение = "
        f"{rkch_quality['disturbance']['psi']:.6f}"
    )


    print(
        "\nЦиглер–Никольс:"
    )


    print(
        f"C0 = "
        f"{C0_zn:.8f}"
    )

    print(
        f"C1 = "
        f"{C1_zn:.8f}"
    )

    print(
        f"Kp = "
        f"{zn['Kp']:.8f}"
    )

    print(
        f"Ti = "
        f"{zn['Ti']:.4f}"
    )

    print(
        f"psi управление = "
        f"{zn_quality['setpoint']['psi']:.6f}"
    )

    print(
        f"psi возмущение = "
        f"{zn_quality['disturbance']['psi']:.6f}"
    )


    print(
        "\nФайлы сохранены в:"
    )

    print(
        OUTPUT_DIR.resolve()
    )


# ============================================================
# ЗАПУСК
# ============================================================

if __name__ == "__main__":

    main()
