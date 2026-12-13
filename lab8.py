# -*- coding: utf-8 -*-

"""
ПРАКТИЧЕСКАЯ РАБОТА №8

Расчет настроечных параметров автоматического регулятора
методом затухающих колебаний

Вариант 4
Регулятор: ПИ

Объект:
    W(s) = 22.9 / (1712*s^2 + 126.4*s + 1) * exp(-30*s)

По заданию:
1. Исходный объект.
2. ПИ-регулятор методом РКЧХ для psi=0.75.
3. Переходные процессы РКЧХ.
4. Настройка методом затухающих колебаний.
5. Переходные процессы.
6. Сравнение методов.

Метод затухающих колебаний:
    - находим C1кр для П-регулятора при psi≈0.75;
    - определяем период Tкр;
    - C0 = 1.5*C1кр/Tкр;
    - затем уточняем C1 ПИ-регулятора до psi≈0.75.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks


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
# 2. ЧИСЛЕННЫЕ НАСТРОЙКИ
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
    "lab8_variant4_results"
)

OUTPUT_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# 3. СЛУЖЕБНЫЕ ФУНКЦИИ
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
# 4. ПЕРЕДАТОЧНАЯ ФУНКЦИЯ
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
# ============================================================

def W_extended(omega):

    s = (
        -M + 1j
    ) * np.asarray(
        omega,
        dtype=float
    )

    return W_object(
        s
    )


# ============================================================
# 6. ПИ ПО РКЧХ
#
# Формулы (7)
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
# 7. КРС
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


    if len(
        indices
    ) == 0:

        raise RuntimeError(
            "Положительный участок КРС не найден."
        )


    breaks = (
        np.flatnonzero(
            np.diff(
                indices
            ) > 1
        )
        +
        1
    )


    groups = np.split(
        indices,
        breaks
    )


    for group in groups:

        if len(
            group
        ) >= 10:

            return (
                omega[group],
                C0[group],
                C1[group]
            )


    raise RuntimeError(
        "Первый положительный виток не найден."
    )


# ============================================================
# 9. МОДЕЛИРОВАНИЕ П/ПИ-РЕГУЛЯТОРА
#
# Если C0=0, получаем П-регулятор.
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


        if j >= 0:

            q_delay = (
                q[j]
            )

        else:

            q_delay = 0.0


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
        not np.isfinite(
            scale
        )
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
        indices
    ) = candidates[0]


    return (
        float(psi),
        float(A1),
        float(A3),
        indices
    )


# ============================================================
# 11. ПЕРИОД КОЛЕБАНИЙ
#
# Берем период между первыми двумя одноименными максимумами.
# ============================================================

def oscillation_period(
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


    if scale < 1e-12:

        return np.nan


    prominence = (
        PEAK_THRESHOLD
        *
        scale
    )


    positive, _ = find_peaks(
        deviation,
        prominence=prominence
    )


    positive = [
        int(i)
        for i in positive
        if (
            deviation[i]
            >
            PEAK_THRESHOLD
            *
            scale
        )
    ]


    if len(
        positive
    ) >= 2:

        return float(
            t[
                positive[1]
            ]
            -
            t[
                positive[0]
            ]
        )


    negative, _ = find_peaks(
        -deviation,
        prominence=prominence
    )


    negative = [
        int(i)
        for i in negative
        if (
            -deviation[i]
            >
            PEAK_THRESHOLD
            *
            scale
        )
    ]


    if len(
        negative
    ) >= 2:

        return float(
            t[
                negative[1]
            ]
            -
            t[
                negative[0]
            ]
        )


    return np.nan


# ============================================================
# 12. ВРЕМЯ ПЕРЕХОДНОГО ПРОЦЕССА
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
# 13. I2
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


    if np.sum(
        mask
    ) < 2:

        return 0.0


    return float(
        np.trapezoid(
            signal[mask]**2,
            t[mask]
        )
    )


# ============================================================
# 14. ПОКАЗАТЕЛИ КАЧЕСТВА
# ============================================================

def evaluate_quality(
        C0,
        C1):

    set_result = simulate_closed_loop(
        C0,
        C1,
        "setpoint",
        T_END_FINAL,
        DT_FINAL
    )


    dist_result = simulate_closed_loop(
        C0,
        C1,
        "disturbance",
        T_END_FINAL,
        DT_FINAL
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


    I2_set = calculate_I2(
        t_set,
        1.0 - y_set,
        Tpp_set
    )


    static_set = abs(
        y_set[-1]
        -
        1
    )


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


    I2_dist = calculate_I2(
        t_dist,
        y_dist,
        Tpp_dist
    )


    static_dist = abs(
        y_dist[-1]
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

            "I2":
                I2_set,

            "static_error":
                static_set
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

            "I2":
                I2_dist,

            "static_error":
                static_dist
        }
    }


# ============================================================
# 15. РКЧХ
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
            "disturbance",
            T_END_SEARCH,
            DT_SEARCH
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
            "РКЧХ: настройки не найдены."
        )


    df = pd.DataFrame(
        rows
    )


    preliminary = (
        df.loc[
            df[
                "I2"
            ].idxmin()
        ]
        .to_dict()
    )


    w0 = preliminary[
        "omega"
    ]


    omega_local = np.linspace(
        0.94 * w0,
        1.06 * w0,
        100
    )


    local_rows = []


    for w in omega_local:

        C0, C1 = (
            pi_rkch_parameters(
                w
            )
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
            "disturbance",
            3000,
            0.10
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
                w,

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
# 16. ПРОВЕРКА РКЧХ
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


    return (
        product,
        abs(
            product
            +
            1
        )
    )


# ============================================================
# 17. ПОИСК C1кр ДЛЯ МЕТОДА ЗАТУХАЮЩИХ КОЛЕБАНИЙ
#
# Требуется П-регулятор:
#
# C0 = 0
#
# и переходный процесс с psi=0.75.
#
# Ищем C1 численно.
# ============================================================

def p_controller_psi(
        C1,
        dt=0.10):

    result = simulate_closed_loop(
        C0=0.0,
        C1=C1,
        mode="disturbance",
        t_end=1800,
        dt=dt
    )


    if result is None:

        return None


    t, y, _ = result


    # Для П-регулятора установившееся значение
    # по возмущению НЕ равно нулю.
    #
    # Для постоянного единичного возмущения:
    #
    # y_inf = K/(1 + K*C1)

    final_value = (
        K
        /
        (
            1.0
            +
            K * C1
        )
    )


    (
        psi,
        A1,
        A3,
        peaks
    ) = damping_degree(
        t,
        y,
        final_value
    )


    T_period = oscillation_period(
        t,
        y,
        final_value
    )


    if not np.isfinite(
        psi
    ):

        return None


    return {

        "C1":
            C1,

        "psi":
            psi,

        "A1":
            A1,

        "A3":
            A3,

        "T":
            T_period,

        "t":
            t,

        "y":
            y,

        "final":
            final_value
    }


# ============================================================
# 18. ГРУБЫЙ ПОИСК C1кр
# ============================================================

def find_damped_critical_gain():

    header(
        "ПОИСК П-РЕГУЛЯТОРА С psi = 0.75"
    )


    rows = []


    # Из практической №7 граница устойчивости была около
    # C1 = 0.2396.
    #
    # Для затухающих колебаний нужное C1 меньше.

    C1_values = np.linspace(
        0.02,
        0.235,
        100
    )


    for C1 in C1_values:

        result = p_controller_psi(
            C1,
            dt=0.10
        )


        if result is None:

            continue


        rows.append({
            "C1":
                result["C1"],

            "psi":
                result["psi"],

            "T":
                result["T"]
        })


    if not rows:

        raise RuntimeError(
            "Не удалось найти "
            "затухающие колебания."
        )


    df = pd.DataFrame(
        rows
    )


    df["error"] = np.abs(
        df["psi"]
        -
        PSI_TARGET
    )


    preliminary = (
        df
        .loc[
            df[
                "error"
            ].idxmin()
        ]
        .to_dict()
    )


    # --------------------------------------------------------
    # Точное уточнение около найденного C1
    # --------------------------------------------------------

    center = preliminary[
        "C1"
    ]


    C1_local = np.linspace(
        max(
            0.001,
            center - 0.01
        ),
        min(
            0.239,
            center + 0.01
        ),
        100
    )


    local_rows = []


    for C1 in C1_local:

        result = p_controller_psi(
            C1,
            dt=0.05
        )


        if result is None:

            continue


        local_rows.append({

            "C1":
                C1,

            "psi":
                result["psi"],

            "T":
                result["T"],

            "error":
                abs(
                    result["psi"]
                    -
                    PSI_TARGET
                )
        })


    local_df = pd.DataFrame(
        local_rows
    )


    best = (
        local_df
        .loc[
            local_df[
                "error"
            ].idxmin()
        ]
        .to_dict()
    )


    C1_crit = float(
        best[
            "C1"
        ]
    )


    final_result = p_controller_psi(
        C1_crit,
        dt=0.05
    )


    return (
        df,
        local_df,
        final_result
    )


# ============================================================
# 19. РАСЧЕТ C0 ПО МЕТОДУ ЗАТУХАЮЩИХ КОЛЕБАНИЙ
#
# Для ПИ:
#
# C0 = 1.5*C1кр/Tкр
#
# Ti = Tкр/1.5
# ============================================================

def calculate_damped_pi(
        C1_crit,
        T_crit):

    C0 = (
        1.5
        *
        C1_crit
        /
        T_crit
    )


    Ti_initial = (
        T_crit
        /
        1.5
    )


    return {

        "C0":
            C0,

        "C1_initial":
            C1_crit,

        "Ti_initial":
            Ti_initial
    }


# ============================================================
# 20. УТОЧНЕНИЕ C1 ПИ-РЕГУЛЯТОРА
#
# По методичке после установки C0
# параметр C1 дополнительно подстраивается
# для получения psi=0.75.
# ============================================================

def pi_psi_for_C1(
        C0,
        C1,
        dt=0.10):

    result = simulate_closed_loop(
        C0,
        C1,
        "disturbance",
        2500,
        dt
    )


    if result is None:

        return None


    t, y, _ = result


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


    if not np.isfinite(
        psi
    ):

        return None


    return {

        "C1":
            C1,

        "psi":
            psi,

        "A1":
            A1,

        "A3":
            A3,

        "error":
            abs(
                psi
                -
                PSI_TARGET
            )
    }


# ============================================================
# 21. ПОДСТРОЙКА C1
# ============================================================

def tune_pi_C1(
        C0,
        C1_initial):

    header(
        "УТОЧНЕНИЕ C1 ПИ-РЕГУЛЯТОРА"
    )


    # Методичка указывает, что обычно
    # C1 уменьшается на 20-30%.
    #
    # Берем более широкий диапазон.

    C1_values = np.linspace(
        0.55 * C1_initial,
        1.05 * C1_initial,
        100
    )


    rows = []


    for C1 in C1_values:

        result = pi_psi_for_C1(
            C0,
            C1,
            dt=0.10
        )


        if result is not None:

            rows.append(
                result
            )


    if not rows:

        raise RuntimeError(
            "Подстройка C1 не выполнена."
        )


    df = pd.DataFrame(
        rows
    )


    preliminary = (
        df.loc[
            df[
                "error"
            ].idxmin()
        ]
        .to_dict()
    )


    center = preliminary[
        "C1"
    ]


    C1_local = np.linspace(
        max(
            0.001,
            center - 0.005
        ),
        center + 0.005,
        100
    )


    local_rows = []


    for C1 in C1_local:

        result = pi_psi_for_C1(
            C0,
            C1,
            dt=0.05
        )


        if result is not None:

            local_rows.append(
                result
            )


    local_df = pd.DataFrame(
        local_rows
    )


    best = (
        local_df
        .loc[
            local_df[
                "error"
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
# 22. ГРАФИК ЗАТУХАЮЩИХ КОЛЕБАНИЙ П-РЕГУЛЯТОРА
# ============================================================

def plot_damped_p(
        result):

    t = result[
        "t"
    ]

    y = result[
        "y"
    ]

    final_value = result[
        "final"
    ]


    plt.figure(
        figsize=(10, 6)
    )


    plt.plot(
        t,
        y,
        linewidth=2,
        label="Y(t)"
    )


    plt.axhline(
        final_value,
        color="black",
        linestyle="--",
        label=(
            f"Yуст="
            f"{final_value:.3f}"
        )
    )


    plt.title(
        "Затухающие колебания "
        "с П-регулятором\n"
        f"C1кр={result['C1']:.6f}, "
        f"psi={result['psi']:.4f}"
    )


    plt.xlabel(
        "t"
    )

    plt.ylabel(
        "Y(t)"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()


    plt.savefig(
        OUTPUT_DIR
        /
        "01_damped_P_oscillations.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 23. КРС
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
        label="КРС"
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
        label="Оптимум"
    )


    plt.xlabel(
        "C1"
    )

    plt.ylabel(
        "C0"
    )


    plt.title(
        "Кривая равной степени колебательности\n"
        f"psi={PSI_TARGET}, m={M:.4f}"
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
# 24. ГРАФИКИ ПЕРЕХОДНЫХ ПРОЦЕССОВ
# ============================================================

def plot_quality(
        data,
        title,
        filename):

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9)
    )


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

    axes[0].grid(True)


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

    axes[1].grid(True)


    for ax in axes:

        ax.set_xlabel(
            "t"
        )

        ax.set_ylabel(
            "Y(t)"
        )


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
# 25. СРАВНЕНИЕ
# ============================================================

def plot_comparison(
        rkch,
        damped):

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
        damped[
            "setpoint"
        ]["t"],
        damped[
            "setpoint"
        ]["y"],
        "--",
        linewidth=2,
        label="Метод затухающих колебаний"
    )


    axes[0].axhline(
        1,
        color="black",
        linestyle=":"
    )


    axes[0].set_title(
        "Управляющее воздействие"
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
        damped[
            "disturbance"
        ]["t"],
        damped[
            "disturbance"
        ]["y"],
        "--",
        linewidth=2,
        label="Метод затухающих колебаний"
    )


    axes[1].axhline(
        0,
        color="black",
        linestyle=":"
    )


    axes[1].set_title(
        "Возмущающее воздействие"
    )

    axes[1].grid(True)

    axes[1].legend()


    for ax in axes:

        ax.set_xlabel(
            "t"
        )

        ax.set_ylabel(
            "Y(t)"
        )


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
# 26. MAIN
# ============================================================

def main():

    header(
        "ПРАКТИЧЕСКАЯ РАБОТА №8"
    )


    print(
        "Метод затухающих колебаний"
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
        f"\npsi = "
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
        "РАСЧЕТ ПИ ПО РКЧХ"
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
        product,
        rkch_error
    ) = check_rkch(
        C0_rkch,
        C1_rkch,
        omega_rkch
    )


    print(
        f"W*R = "
        f"{product.real:.12f} "
        f"+ j({product.imag:.12f})"
    )

    print(
        f"|W*R+1| = "
        f"{rkch_error:.3e}"
    )


    rkch_quality = evaluate_quality(
        C0_rkch,
        C1_rkch
    )


    # ========================================================
    # П-РЕГУЛЯТОР С psi=0.75
    # ========================================================

    (
        p_search,
        p_local,
        p_result
    ) = find_damped_critical_gain()


    C1_crit = float(
        p_result[
            "C1"
        ]
    )

    T_crit = float(
        p_result[
            "T"
        ]
    )


    header(
        "ИСХОДНЫЕ ДАННЫЕ МЕТОДА "
        "ЗАТУХАЮЩИХ КОЛЕБАНИЙ"
    )


    print(
        f"C1кр = "
        f"{C1_crit:.10f}"
    )

    print(
        f"psi = "
        f"{p_result['psi']:.8f}"
    )

    print(
        f"A1 = "
        f"{p_result['A1']:.8f}"
    )

    print(
        f"A3 = "
        f"{p_result['A3']:.8f}"
    )

    print(
        f"Tкр = "
        f"{T_crit:.6f}"
    )


    # ========================================================
    # C0
    # ========================================================

    damped_initial = (
        calculate_damped_pi(
            C1_crit,
            T_crit
        )
    )


    C0_damped = float(
        damped_initial[
            "C0"
        ]
    )


    print(
        "\nНачальные настройки ПИ:"
    )


    print(
        f"C0 = "
        f"1.5*C1кр/Tкр = "
        f"{C0_damped:.10f}"
    )


    print(
        f"C1 начальное = "
        f"{C1_crit:.10f}"
    )


    print(
        f"Ti начальное = "
        f"Tкр/1.5 = "
        f"{damped_initial['Ti_initial']:.6f}"
    )


    # ========================================================
    # УТОЧНЕНИЕ C1
    # ========================================================

    (
        tune_search,
        tune_local,
        tune_best
    ) = tune_pi_C1(
        C0_damped,
        C1_crit
    )


    C1_damped = float(
        tune_best[
            "C1"
        ]
    )


    Kp_damped = (
        C1_damped
    )


    Ti_damped = (
        C1_damped
        /
        C0_damped
    )


    print(
        "\nУточненная настройка:"
    )


    print(
        f"C0 = "
        f"{C0_damped:.10f}"
    )

    print(
        f"C1 = "
        f"{C1_damped:.10f}"
    )

    print(
        f"Kp = "
        f"{Kp_damped:.10f}"
    )

    print(
        f"Ti = "
        f"{Ti_damped:.6f}"
    )

    print(
        f"psi при уточнении = "
        f"{tune_best['psi']:.8f}"
    )


    # ========================================================
    # ПЕРЕХОДНЫЕ ПРОЦЕССЫ
    # ========================================================

    damped_quality = evaluate_quality(
        C0_damped,
        C1_damped
    )


    if damped_quality is None:

        raise RuntimeError(
            "Не удалось рассчитать "
            "переходные процессы."
        )


    # ========================================================
    # СРАВНЕНИЕ
    # ========================================================

    header(
        "СРАВНЕНИЕ РЕЗУЛЬТАТОВ"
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


        "Метод затухающих колебаний": [

            C0_damped,

            C1_damped,

            Kp_damped,

            Ti_damped,

            damped_quality[
                "setpoint"
            ]["Tpp"],

            damped_quality[
                "setpoint"
            ]["overshoot"],

            damped_quality[
                "setpoint"
            ]["psi"],

            damped_quality[
                "setpoint"
            ]["I2"],

            damped_quality[
                "disturbance"
            ]["Tpp"],

            damped_quality[
                "disturbance"
            ]["Ydyn"],

            damped_quality[
                "disturbance"
            ]["psi"],

            damped_quality[
                "disturbance"
            ]["I2"],

            damped_quality[
                "setpoint"
            ]["static_error"],

            damped_quality[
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

    plot_damped_p(
        p_result
    )


    plot_krs(
        rkch_best
    )


    plot_quality(
        rkch_quality,
        "РКЧХ",
        "03_RKCH_responses.png"
    )


    plot_quality(
        damped_quality,
        "Метод затухающих колебаний",
        "04_damped_method_responses.png"
    )


    plot_comparison(
        rkch_quality,
        damped_quality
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


    p_local.to_excel(
        OUTPUT_DIR
        /
        "02_P_controller_search.xlsx",
        index=False
    )


    tune_local.to_excel(
        OUTPUT_DIR
        /
        "03_PI_C1_tuning.xlsx",
        index=False
    )


    rkch_local.to_excel(
        OUTPUT_DIR
        /
        "04_RKCH_search.xlsx",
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

        "Damped setpoint":
            damped_quality[
                "setpoint"
            ]["y"],

        "Damped disturbance":
            damped_quality[
                "disturbance"
            ]["y"]
    })


    responses.to_excel(
        OUTPUT_DIR
        /
        "05_responses.xlsx",
        index=False
    )


    # ========================================================
    # ИТОГ
    # ========================================================

    header(
        "ИТОГОВЫЕ РЕЗУЛЬТАТЫ"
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
        "\nМетод затухающих колебаний:"
    )

    print(
        f"C1кр = "
        f"{C1_crit:.8f}"
    )

    print(
        f"Tкр = "
        f"{T_crit:.4f}"
    )

    print(
        f"C0 = "
        f"{C0_damped:.8f}"
    )

    print(
        f"C1 = "
        f"{C1_damped:.8f}"
    )

    print(
        f"Kp = "
        f"{Kp_damped:.8f}"
    )

    print(
        f"Ti = "
        f"{Ti_damped:.4f}"
    )

    print(
        f"psi управление = "
        f"{damped_quality['setpoint']['psi']:.6f}"
    )

    print(
        f"psi возмущение = "
        f"{damped_quality['disturbance']['psi']:.6f}"
    )


    print(
        "\nРезультаты сохранены:"
    )

    print(
        OUTPUT_DIR.resolve()
    )


# ============================================================
# ЗАПУСК
# ============================================================

if __name__ == "__main__":

    main()
