# -*- coding: utf-8 -*-

"""
ПРАКТИЧЕСКАЯ РАБОТА №6

Расчет настроечных параметров автоматических регуляторов
по кривой разгона объекта управления

Вариант 4

Исходный объект:
    W(s) = 22.9 / (1712*s^2 + 126.4*s + 1) * exp(-30*s)

Закон регулирования:
    ПИ

По заданию:
    1. Исходная модель объекта.
    2. Расчет ПИ методом РКЧХ при psi=0.75.
    3. Переходные процессы и показатели качества.
    4. Получение приближенной модели первого порядка.
    5. Расчет ПИ методом ВТИ.
    6. Переходные процессы для настроек ВТИ на исходном объекте.
    7. Сравнение методов.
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

# Для практической №6 по заданию
PSI_TARGET = 0.75

M = (
    -np.log(1.0 - PSI_TARGET)
    /
    (2.0 * np.pi)
)


# ============================================================
# 2. НАСТРОЙКИ ЧИСЛЕННОГО РАСЧЕТА
# ============================================================

DT_SEARCH = 0.20
DT_FINAL = 0.05

T_END_SEARCH = 2500.0
T_END_FINAL = 3500.0

KRS_W_MIN = 1e-5
KRS_W_MAX = 0.08
KRS_GRID = 10000

PEAK_THRESHOLD = 0.001


# ============================================================
# 3. ПАПКА РЕЗУЛЬТАТОВ
# ============================================================

OUTPUT_DIR = Path(
    "lab6_variant4_results"
)

OUTPUT_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# 4. СЛУЖЕБНЫЕ ФУНКЦИИ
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
        "=" * 85
    )

    print(text)

    print(
        "=" * 85
    )


# ============================================================
# 5. РАСШИРЕННАЯ ЧАСТОТНАЯ ХАРАКТЕРИСТИКА
#
# s = (-m + j)*omega
# ============================================================

def W_extended(omega):

    omega = np.asarray(
        omega,
        dtype=float
    )

    s = (
        -M + 1j
    ) * omega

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
# 6. ПИ-РЕГУЛЯТОР ПО ФОРМУЛЕ (7)
#
# R(s) = C1 + C0/s
#
# C0 = omega*(1+m^2)*Im(1/W)
#
# C1 = -Re(1/W) + m*Im(1/W)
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
# 7. КРС ДЛЯ ПИ-РЕГУЛЯТОРА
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
# 9. МОДЕЛИРОВАНИЕ ИСХОДНОГО ОБЪЕКТА
#
# T2*y'' + T1*y' + y = K*q(t-TAU)
#
# ПИ:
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


    delay_float = (
        TAU / dt
    )

    delay_steps = int(
        round(delay_float)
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

        # ПИ-регулятор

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


        delay_index = (
            i
            -
            delay_steps
        )


        if delay_index >= 0:

            q_delay = q[
                delay_index
            ]

        else:

            q_delay = 0.0


        acceleration = (
            K * q_delay
            -
            T1 * dy[i]
            -
            y[i]
        ) / T2


        # Полунеявный Эйлер

        dy[i + 1] = (
            dy[i]
            +
            acceleration * dt
        )

        y[i + 1] = (
            y[i]
            +
            dy[i + 1] * dt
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
        C0 * integral_error[-1]
    )


    return (
        t,
        y,
        u
    )


# ============================================================
# 10. РАЗОМКНУТАЯ КРИВАЯ РАЗГОНА
#
# Для единичной ступени:
#
# T2*y'' + T1*y' + y = K
#
# после запаздывания.
# ============================================================

def simulate_step_object(
        t_end=1000.0,
        dt=0.05):

    delay_float = (
        TAU / dt
    )

    delay_steps = int(
        round(delay_float)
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


    for i in range(
        n - 1
    ):

        if (
            i
            -
            delay_steps
            >= 0
        ):

            input_delay = 1.0

        else:

            input_delay = 0.0


        acceleration = (
            K * input_delay
            -
            T1 * dy[i]
            -
            y[i]
        ) / T2


        dy[i + 1] = (
            dy[i]
            +
            acceleration * dt
        )

        y[i + 1] = (
            y[i]
            +
            dy[i + 1] * dt
        )


    return (
        t,
        y,
        dy
    )


# ============================================================
# 11. АППРОКСИМАЦИЯ КРИВОЙ РАЗГОНА
#
# Графоаналитический метод касательной.
#
# Находим максимальный наклон кривой разгона.
#
# Касательная:
#
# y = y_i + slope*(t-t_i)
#
# Ее пересечение:
#
# с y=0:
# tau_approx
#
# с y=K:
# tau_approx + T_approx
# ============================================================

def approximate_by_tangent(
        t,
        y,
        dy):

    # Не рассматриваем самый первый участок

    valid = (
        t >= TAU
    )

    indices = np.flatnonzero(
        valid
    )


    # Максимальный наклон

    local_index = np.argmax(
        dy[indices]
    )

    i_inflection = int(
        indices[
            local_index
        ]
    )


    t_i = float(
        t[
            i_inflection
        ]
    )

    y_i = float(
        y[
            i_inflection
        ]
    )

    slope = float(
        dy[
            i_inflection
        ]
    )


    if slope <= 0:

        raise RuntimeError(
            "Не удалось определить касательную."
        )


    # Пересечение с y = 0

    tau_approx = (
        t_i
        -
        y_i / slope
    )


    # Пересечение с y = K

    t_K = (
        t_i
        +
        (
            K - y_i
        ) / slope
    )


    T_approx = (
        t_K
        -
        tau_approx
    )


    return {

        "index":
            i_inflection,

        "t_inflection":
            t_i,

        "y_inflection":
            y_i,

        "slope":
            slope,

        "tau":
            float(
                tau_approx
            ),

        "T":
            float(
                T_approx
            ),

        "t_K":
            float(
                t_K
            )
    }


# ============================================================
# 12. ПРИБЛИЖЕННАЯ МОДЕЛЬ ПЕРВОГО ПОРЯДКА
#
# W_appr = K/(T*s+1)*exp(-tau*s)
# ============================================================

def first_order_step_response(
        t,
        T_approx,
        tau_approx):

    y = np.zeros_like(
        t
    )

    active = (
        t >= tau_approx
    )

    y[active] = (
        K
        *
        (
            1.0
            -
            np.exp(
                -(
                    t[active]
                    -
                    tau_approx
                )
                /
                T_approx
            )
        )
    )

    return y


# ============================================================
# 13. СТЕПЕНЬ ЗАТУХАНИЯ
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


    positive_idx, _ = find_peaks(
        deviation,
        prominence=prominence
    )


    negative_idx, _ = find_peaks(
        -deviation,
        prominence=prominence
    )


    positive = [
        int(i)
        for i in positive_idx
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
        for i in negative_idx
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
# 14. ВРЕМЯ ПЕРЕХОДНОГО ПРОЦЕССА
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
# 15. I2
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
        trapz(
            signal[mask]**2,
            t[mask]
        )
    )


# ============================================================
# 16. ПОКАЗАТЕЛИ КАЧЕСТВА
# ============================================================

def quality_indicators(
        C0,
        C1):

    set_result = simulate_closed_loop(
        C0,
        C1,
        mode="setpoint",
        t_end=T_END_FINAL,
        dt=DT_FINAL
    )


    dist_result = simulate_closed_loop(
        C0,
        C1,
        mode="disturbance",
        t_end=T_END_FINAL,
        dt=DT_FINAL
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
    # Управляющее воздействие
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
    # Возмущающее воздействие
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
# 17. ОЦЕНКА КАНДИДАТА РКЧХ
# ============================================================

def evaluate_rkch_candidate(
        C0,
        C1):

    result = simulate_closed_loop(
        C0,
        C1,
        mode="disturbance",
        t_end=T_END_SEARCH,
        dt=DT_SEARCH
    )


    if result is None:

        return None


    (
        t,
        y,
        _
    ) = result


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
        _,
        _,
        _
    ) = damping_degree(
        t,
        y,
        0.0
    )


    return {

        "I2":
            float(I2),

        "psi":
            (
                float(psi)
                if np.isfinite(
                    psi
                )
                else np.nan
            ),

        "Tpp":
            float(Tpp)
    }


# ============================================================
# 18. ПОИСК ОПТИМУМА ПИ ПО КРС
# ============================================================

def optimize_pi_rkch():

    (
        omega,
        C0_curve,
        C1_curve
    ) = first_positive_segment()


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


    indices = np.unique(
        np.linspace(
            start,
            end,
            160
        ).astype(int)
    )


    rows = []


    for index in indices:

        C0 = float(
            C0_curve[
                index
            ]
        )

        C1 = float(
            C1_curve[
                index
            ]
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


        result = evaluate_rkch_candidate(
            C0,
            C1
        )


        if result is None:

            continue


        row = {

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
                result[
                    "I2"
                ],

            "psi":
                result[
                    "psi"
                ],

            "Tpp":
                result[
                    "Tpp"
                ]
        }


        rows.append(
            row
        )


    if not rows:

        raise RuntimeError(
            "Оптимум РКЧХ не найден."
        )


    df = pd.DataFrame(
        rows
    )


    best_index = (
        df[
            "I2"
        ].idxmin()
    )


    best = (
        df
        .loc[
            best_index
        ]
        .to_dict()
    )


    return (
        df,
        best
    )


# ============================================================
# 19. УТОЧНЕНИЕ РКЧХ ВОКРУГ МИНИМУМА
# ============================================================

def refine_pi_rkch(
        omega_center):

    w_min = max(
        KRS_W_MIN,
        0.92
        *
        omega_center
    )


    w_max = (
        1.08
        *
        omega_center
    )


    omega_values = np.linspace(
        w_min,
        w_max,
        100
    )


    rows = []


    for omega in omega_values:

        (
            C0,
            C1
        ) = pi_rkch_parameters(
            omega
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
            t_end=3000,
            dt=0.10
        )


        if result is None:

            continue


        t, y, _ = result


        Tpp = settling_time(
            t,
            y,
            0.0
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


        (
            psi,
            _,
            _,
            _
        ) = damping_degree(
            t,
            y,
            0.0
        )


        rows.append({

            "omega":
                float(omega),

            "C0":
                C0,

            "C1":
                C1,

            "I2":
                I2,

            "psi":
                psi,

            "Tpp":
                Tpp
        })


    if not rows:

        raise RuntimeError(
            "Уточнение РКЧХ не выполнено."
        )


    df = pd.DataFrame(
        rows
    )


    best = (
        df
        .loc[
            df["I2"].idxmin()
        ]
        .to_dict()
    )


    return (
        df,
        best
    )


# ============================================================
# 20. ПРОВЕРКА УСЛОВИЯ РКЧХ
# ============================================================

def check_rkch(
        C0,
        C1,
        omega):

    s = (
        -M + 1j
    ) * omega


    W = (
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
        1.0
    )


    return (
        product,
        float(error)
    )


# ============================================================
# 21. МЕТОД ВТИ
#
# epsilon = Yуст/(T*X)
#
# При единичной ступени:
#
# X = 1
# Yуст = K
#
# epsilon = K/T
#
# rho = 1/K
#
# Формулы выбираются по tau/T.
# ============================================================

def calculate_vti(
        T_approx,
        tau_approx):

    X = 1.0

    Y_ust = K


    epsilon = (
        Y_ust
        /
        (
            T_approx
            *
            X
        )
    )


    rho = (
        1.0 / K
    )


    ratio = (
        tau_approx
        /
        T_approx
    )


    if ratio < 0.2:

        # --------------------------------------------
        # tau/T < 0.2
        #
        # PI:
        #
        # Kp = 0.9/(epsilon*tau)
        # Ti = 3.3*tau
        # --------------------------------------------

        Kp = (
            0.9
            /
            (
                epsilon
                *
                tau_approx
            )
        )

        Ti = (
            3.3
            *
            tau_approx
        )

        region = (
            "tau/T < 0.2"
        )


    elif ratio < 1.5:

        # --------------------------------------------
        # 0.2 < tau/T < 1.5
        #
        # PI:
        #
        # Kp =
        # rho*(epsilon*rho*tau + 0.6)
        # --------------------------------
        # 2.6*(epsilon*rho*tau - 0.08)
        #
        # Ti = 0.8/(epsilon*rho)
        # --------------------------------------------

        numerator = (
            rho
            *
            (
                epsilon
                *
                rho
                *
                tau_approx
                +
                0.6
            )
        )


        denominator = (
            2.6
            *
            (
                epsilon
                *
                rho
                *
                tau_approx
                -
                0.08
            )
        )


        if denominator <= 0:

            raise RuntimeError(
                "Формула ВТИ дала "
                "неположительный знаменатель."
            )


        Kp = (
            numerator
            /
            denominator
        )


        Ti = (
            0.8
            /
            (
                epsilon
                *
                rho
            )
        )


        region = (
            "0.2 <= tau/T < 1.5"
        )


    else:

        # --------------------------------------------
        # tau/T >= 1.5
        #
        # PI:
        #
        # Kp = 1/(2*K)
        # Ti = 0.6*tau
        # --------------------------------------------

        Kp = (
            1.0
            /
            (
                2.0 * K
            )
        )


        Ti = (
            0.6
            *
            tau_approx
        )


        region = (
            "tau/T >= 1.5"
        )


    C1 = Kp

    C0 = (
        Kp
        /
        Ti
    )


    return {

        "epsilon":
            epsilon,

        "rho":
            rho,

        "tau_T":
            ratio,

        "region":
            region,

        "Kp":
            Kp,

        "Ti":
            Ti,

        "C0":
            C0,

        "C1":
            C1
    }


# ============================================================
# 22. ГРАФИК КРИВОЙ РАЗГОНА И КАСАТЕЛЬНОЙ
# ============================================================

def plot_acceleration_curve(
        t,
        y,
        approx):

    i = approx[
        "index"
    ]

    t_i = approx[
        "t_inflection"
    ]

    y_i = approx[
        "y_inflection"
    ]

    slope = approx[
        "slope"
    ]

    tau_approx = approx[
        "tau"
    ]

    t_K = approx[
        "t_K"
    ]


    t_tangent = np.linspace(
        max(
            0,
            tau_approx - 30
        ),
        t_K + 30,
        300
    )


    y_tangent = (
        y_i
        +
        slope
        *
        (
            t_tangent
            -
            t_i
        )
    )


    plt.figure(
        figsize=(10, 6)
    )


    plt.plot(
        t,
        y,
        linewidth=2,
        label="Кривая разгона исходного объекта"
    )


    plt.plot(
        t_tangent,
        y_tangent,
        "--",
        linewidth=2,
        label="Касательная"
    )


    plt.axhline(
        K,
        color="black",
        linestyle=":",
        label=f"Yуст = {K}"
    )


    plt.axvline(
        tau_approx,
        linestyle="--",
        label=(
            f"tau_апр = "
            f"{tau_approx:.2f}"
        )
    )


    plt.axvline(
        t_K,
        linestyle=":",
        label=(
            f"tau_апр + T_апр = "
            f"{t_K:.2f}"
        )
    )


    plt.scatter(
        [t_i],
        [y_i],
        s=80,
        zorder=10,
        label="Точка перегиба"
    )


    plt.xlim(
        0,
        600
    )


    plt.ylim(
        min(
            -1,
            np.min(y)
        ),
        K * 1.15
    )


    plt.xlabel(
        "t"
    )

    plt.ylabel(
        "Y(t)"
    )


    plt.title(
        "Графоаналитическая обработка "
        "кривой разгона"
    )


    plt.grid(True)

    plt.legend()

    plt.tight_layout()


    path = (
        OUTPUT_DIR
        /
        "01_acceleration_curve.png"
    )


    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 23. СРАВНЕНИЕ ТОЧНОЙ И ПРИБЛИЖЕННОЙ МОДЕЛИ
# ============================================================

def plot_model_comparison(
        t,
        y_exact,
        y_approx):

    plt.figure(
        figsize=(10, 6)
    )


    plt.plot(
        t,
        y_exact,
        linewidth=2,
        label="Исходный объект"
    )


    plt.plot(
        t,
        y_approx,
        "--",
        linewidth=2,
        label="Приближенная модель"
    )


    plt.xlabel(
        "t"
    )

    plt.ylabel(
        "Y(t)"
    )


    plt.title(
        "Сравнение кривых разгона "
        "исходной и приближенной моделей"
    )


    plt.xlim(
        0,
        800
    )


    plt.grid(True)

    plt.legend()

    plt.tight_layout()


    plt.savefig(
        OUTPUT_DIR
        /
        "02_model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 24. ГРАФИК КРС
# ============================================================

def plot_krs(
        rkch_best):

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
            rkch_best[
                "C1"
            ]
        ],
        [
            rkch_best[
                "C0"
            ]
        ],
        color="red",
        s=100,
        zorder=10,
        label="Оптимальная точка"
    )


    plt.annotate(
        f"C1={rkch_best['C1']:.5f}\n"
        f"C0={rkch_best['C0']:.6f}",
        (
            rkch_best["C1"],
            rkch_best["C0"]
        ),
        xytext=(
            25,
            25
        ),
        textcoords="offset points",
        arrowprops=dict(
            arrowstyle="->"
        )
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
        "03_PI_KRS.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 25. ПЕРЕХОДНЫЕ ПРОЦЕССЫ ОДНОГО МЕТОДА
# ============================================================

def plot_method_responses(
        data,
        method_name,
        filename):

    set_data = data[
        "setpoint"
    ]

    dist_data = data[
        "disturbance"
    ]


    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9)
    )


    axes[0].plot(
        set_data["t"],
        set_data["y"],
        linewidth=2
    )

    axes[0].axhline(
        1,
        color="black",
        linestyle="--"
    )

    axes[0].set_title(
        f"{method_name}: "
        "управляющее воздействие"
    )

    axes[0].set_xlabel(
        "t"
    )

    axes[0].set_ylabel(
        "Y(t)"
    )

    axes[0].grid(True)


    axes[1].plot(
        dist_data["t"],
        dist_data["y"],
        linewidth=2
    )

    axes[1].axhline(
        0,
        color="black",
        linestyle="--"
    )

    axes[1].set_title(
        f"{method_name}: "
        "возмущающее воздействие"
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
# 26. СРАВНЕНИЕ ПЕРЕХОДНЫХ ПРОЦЕССОВ
# ============================================================

def plot_response_comparison(
        rkch_data,
        vti_data):

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9)
    )


    axes[0].plot(
        rkch_data[
            "setpoint"
        ]["t"],
        rkch_data[
            "setpoint"
        ]["y"],
        linewidth=2,
        label="РКЧХ"
    )


    axes[0].plot(
        vti_data[
            "setpoint"
        ]["t"],
        vti_data[
            "setpoint"
        ]["y"],
        "--",
        linewidth=2,
        label="ВТИ"
    )


    axes[0].axhline(
        1,
        color="black",
        linestyle=":"
    )


    axes[0].set_title(
        "Сравнение по управляющему воздействию"
    )

    axes[0].set_xlabel(
        "t"
    )

    axes[0].set_ylabel(
        "Y(t)"
    )

    axes[0].grid(True)

    axes[0].legend()


    axes[1].plot(
        rkch_data[
            "disturbance"
        ]["t"],
        rkch_data[
            "disturbance"
        ]["y"],
        linewidth=2,
        label="РКЧХ"
    )


    axes[1].plot(
        vti_data[
            "disturbance"
        ]["t"],
        vti_data[
            "disturbance"
        ]["y"],
        "--",
        linewidth=2,
        label="ВТИ"
    )


    axes[1].axhline(
        0,
        color="black",
        linestyle=":"
    )


    axes[1].set_title(
        "Сравнение по возмущающему воздействию"
    )

    axes[1].set_xlabel(
        "t"
    )

    axes[1].set_ylabel(
        "Y(t)"
    )

    axes[1].grid(True)

    axes[1].legend()


    plt.tight_layout()


    plt.savefig(
        OUTPUT_DIR
        /
        "06_response_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 27. ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():

    # --------------------------------------------------------
    # Исходные данные
    # --------------------------------------------------------

    header(
        "ПРАКТИЧЕСКАЯ РАБОТА №6"
    )


    print(
        "Вариант 4"
    )

    print(
        "Регулятор: ПИ"
    )


    print(
        "\nИсходный объект:"
    )

    print(
        f"W(s) = "
        f"{K}/"
        f"({T2}s^2 + {T1}s + 1)"
        f"*exp(-{TAU}s)"
    )


    print(
        f"\npsi для РКЧХ = "
        f"{PSI_TARGET}"
    )

    print(
        f"m = {M:.9f}"
    )


    # ========================================================
    # ПУНКТ 2.
    # РКЧХ
    # ========================================================

    header(
        "РАСЧЕТ ПИ-РЕГУЛЯТОРА МЕТОДОМ РКЧХ"
    )


    (
        rkch_search,
        rkch_preliminary
    ) = optimize_pi_rkch()


    (
        rkch_refine,
        rkch_best
    ) = refine_pi_rkch(
        rkch_preliminary[
            "omega"
        ]
    )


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
        "\nПроверка:"
    )

    print(
        f"W*R = "
        f"{rkch_product.real:.12f} "
        f"+ j({rkch_product.imag:.12f})"
    )

    print(
        f"|W*R+1| = "
        f"{rkch_error:.3e}"
    )


    # ========================================================
    # ПУНКТ 3.
    # ПЕРЕХОДНЫЕ ПРОЦЕССЫ РКЧХ
    # ========================================================

    rkch_quality = quality_indicators(
        C0_rkch,
        C1_rkch
    )


    if rkch_quality is None:

        raise RuntimeError(
            "Не удалось промоделировать РКЧХ."
        )


    # ========================================================
    # ПУНКТ 4.
    # КРИВАЯ РАЗГОНА И АППРОКСИМАЦИЯ
    # ========================================================

    header(
        "ГРАФОАНАЛИТИЧЕСКАЯ АППРОКСИМАЦИЯ"
    )


    (
        t_acc,
        y_acc,
        dy_acc
    ) = simulate_step_object(
        t_end=1200,
        dt=0.05
    )


    approx = approximate_by_tangent(
        t_acc,
        y_acc,
        dy_acc
    )


    T_approx = approx[
        "T"
    ]

    tau_approx = approx[
        "tau"
    ]


    print(
        f"Точка перегиба:"
    )

    print(
        f"t* = "
        f"{approx['t_inflection']:.4f}"
    )

    print(
        f"Y* = "
        f"{approx['y_inflection']:.4f}"
    )

    print(
        f"Максимальный наклон = "
        f"{approx['slope']:.8f}"
    )


    print(
        "\nПараметры приближенной модели:"
    )

    print(
        f"k = {K:.6f}"
    )

    print(
        f"tau_апр = "
        f"{tau_approx:.6f}"
    )

    print(
        f"T_апр = "
        f"{T_approx:.6f}"
    )


    print(
        "\nПриближенная модель:"
    )

    print(
        f"Wапр(s) = "
        f"{K:.6f}/"
        f"({T_approx:.6f}s + 1)"
        f"*exp(-{tau_approx:.6f}s)"
    )


    y_approx = (
        first_order_step_response(
            t_acc,
            T_approx,
            tau_approx
        )
    )


    model_RMSE = np.sqrt(
        np.mean(
            (
                y_acc
                -
                y_approx
            )**2
        )
    )


    print(
        f"\nRMSE аппроксимации = "
        f"{model_RMSE:.6f}"
    )


    # ========================================================
    # ПУНКТ 5.
    # ВТИ
    # ========================================================

    header(
        "РАСЧЕТ ПИ-РЕГУЛЯТОРА МЕТОДОМ ВТИ"
    )


    vti = calculate_vti(
        T_approx,
        tau_approx
    )


    C0_vti = float(
        vti[
            "C0"
        ]
    )

    C1_vti = float(
        vti[
            "C1"
        ]
    )


    print(
        f"epsilon = "
        f"{vti['epsilon']:.9f}"
    )

    print(
        f"rho = "
        f"{vti['rho']:.9f}"
    )

    print(
        f"tau/T = "
        f"{vti['tau_T']:.6f}"
    )

    print(
        f"Область формул: "
        f"{vti['region']}"
    )


    print(
        f"\nKp = "
        f"{vti['Kp']:.8f}"
    )

    print(
        f"Ti = "
        f"{vti['Ti']:.8f}"
    )

    print(
        f"C1 = "
        f"{C1_vti:.8f}"
    )

    print(
        f"C0 = "
        f"{C0_vti:.8f}"
    )


    # ========================================================
    # ПУНКТ 6.
    # ВТИ НА ИСХОДНОМ ОБЪЕКТЕ
    # ========================================================

    vti_quality = quality_indicators(
        C0_vti,
        C1_vti
    )


    if vti_quality is None:

        raise RuntimeError(
            "Не удалось промоделировать ВТИ."
        )


    # ========================================================
    # ПУНКТ 7.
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


        "ВТИ": [

            C0_vti,

            C1_vti,

            vti[
                "Kp"
            ],

            vti[
                "Ti"
            ],

            vti_quality[
                "setpoint"
            ]["Tpp"],

            vti_quality[
                "setpoint"
            ]["overshoot"],

            vti_quality[
                "setpoint"
            ]["psi"],

            vti_quality[
                "setpoint"
            ]["I2"],

            vti_quality[
                "disturbance"
            ]["Tpp"],

            vti_quality[
                "disturbance"
            ]["Ydyn"],

            vti_quality[
                "disturbance"
            ]["psi"],

            vti_quality[
                "disturbance"
            ]["I2"],

            vti_quality[
                "setpoint"
            ]["static_error"],

            vti_quality[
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

    plot_acceleration_curve(
        t_acc,
        y_acc,
        approx
    )


    plot_model_comparison(
        t_acc,
        y_acc,
        y_approx
    )


    plot_krs(
        rkch_best
    )


    plot_method_responses(
        rkch_quality,
        "РКЧХ",
        "04_RKCH_responses.png"
    )


    plot_method_responses(
        vti_quality,
        "ВТИ",
        "05_VTI_responses.png"
    )


    plot_response_comparison(
        rkch_quality,
        vti_quality
    )


    # ========================================================
    # EXCEL
    # ========================================================

    comparison.to_excel(
        OUTPUT_DIR
        /
        "01_method_comparison.xlsx",
        index=False
    )


    rkch_refine.to_excel(
        OUTPUT_DIR
        /
        "02_RKCH_search.xlsx",
        index=False
    )


    acceleration_df = pd.DataFrame({

        "t":
            t_acc,

        "Y исходное":
            y_acc,

        "Y приближенное":
            y_approx
    })


    acceleration_df.to_excel(
        OUTPUT_DIR
        /
        "03_acceleration_curve.xlsx",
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

        "VTI setpoint":
            vti_quality[
                "setpoint"
            ]["y"],

        "VTI disturbance":
            vti_quality[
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
        "\nТОЧНАЯ МОДЕЛЬ:"
    )

    print(
        f"W(s) = "
        f"{K}/"
        f"({T2}s^2 + {T1}s + 1)"
        f"*exp(-{TAU}s)"
    )


    print(
        "\nПРИБЛИЖЕННАЯ МОДЕЛЬ:"
    )

    print(
        f"Wапр(s) = "
        f"{K:.6f}/"
        f"({T_approx:.6f}s + 1)"
        f"*exp(-{tau_approx:.6f}s)"
    )


    print(
        f"\nRMSE = "
        f"{model_RMSE:.6f}"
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
        f"Kp = "
        f"{Kp_rkch:.8f}"
    )

    print(
        f"Ti = "
        f"{Ti_rkch:.8f}"
    )

    print(
        f"psi возмущение = "
        f"{rkch_quality['disturbance']['psi']:.6f}"
    )


    print(
        "\nВТИ:"
    )

    print(
        f"C0 = "
        f"{C0_vti:.8f}"
    )

    print(
        f"C1 = "
        f"{C1_vti:.8f}"
    )

    print(
        f"Kp = "
        f"{vti['Kp']:.8f}"
    )

    print(
        f"Ti = "
        f"{vti['Ti']:.8f}"
    )

    print(
        f"psi возмущение = "
        f"{vti_quality['disturbance']['psi']:.6f}"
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
