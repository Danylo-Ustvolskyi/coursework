import math
import numpy as np

# ===== Matplotlib backend (важно: ДО pyplot) =====
import matplotlib
matplotlib.use("TkAgg")  # если вдруг нет Tk, скажешь — переключим на QtAgg

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ====== ======================================================
#                 НАСТРОЙКИ (ВАРИАНТ 1)
# ============================================================
L1 = 5.0
L2 = 3.0
v = 80.0  # скорость из варианта (в "единицах в секунду")

# Исходные точки и ориентации захвата (psi, градусы)
x_start, y_start, psi_start_deg = 3.3, 5.5, 0.0
x_end,   y_end,   psi_end_deg   = 3.4, 1.2, -180.0

# Масштаб единиц: чтобы время не было микроскопическим.
# Если считать, что 1 ед = 100 мм, то v=80 мм/с -> нормальный T (~5.4 c)
SCALE = 100.0  # поставь 1.0, если у тебя все уже в мм

dt = 0.02  # шаг по времени (сек), 0.02 = 50 Гц

# Сохранение результатов
SAVE_FIGURES = True
FIG_DPI = 300
SAVE_CSV = True
CSV_NAME = "results.csv"

# ============================================================
#                 УТИЛИТЫ ДЛЯ УГЛОВ
# ============================================================
def deg2rad(d): return d * math.pi / 180.0
def rad2deg(r): return r * 180.0 / math.pi

def wrap_pi(a):
    """Свести угол к (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi

def ang_diff(a, b):
    """Самая короткая разница b-a в (-pi, pi]."""
    return wrap_pi(b - a)

# ============================================================
#                 КИНЕМАТИКА
# ============================================================
def ik_solutions(x, y, psi, L1, L2):
    """
    Обратная кинематика плоского 3DOF:
      x = L1 cos q1 + L2 cos(q1+q2)
      y = L1 sin q1 + L2 sin(q1+q2)
      psi = q1+q2+q3
    Возвращает 2 решения: "локоть вверх" и "локоть вниз".
    """
    r2 = x*x + y*y
    r = math.sqrt(r2)

    # Проверка достижимости
    if r > (L1 + L2) + 1e-9 or r < abs(L1 - L2) - 1e-9:
        raise ValueError(
            f"Точка недосяжна: r={r:.4f}, диапазон [{abs(L1-L2):.4f}..{(L1+L2):.4f}]"
        )

    c2 = (r2 - L1*L1 - L2*L2) / (2.0 * L1 * L2)
    c2 = max(-1.0, min(1.0, c2))
    s2_abs = math.sqrt(max(0.0, 1.0 - c2*c2))

    sols = []
    for s2 in (s2_abs, -s2_abs):
        q2 = math.atan2(s2, c2)
        q1 = math.atan2(y, x) - math.atan2(L2*s2, L1 + L2*c2)
        q3 = psi - q1 - q2
        sols.append(np.array([wrap_pi(q1), wrap_pi(q2), wrap_pi(q3)], dtype=float))
    return sols

def choose_elbow_down(solutions):
    """Берем решение с Q2 < 0 (локоть вниз). Если оба >=0 — берем то, где |Q2| больше."""
    sols = list(solutions)
    neg = [q for q in sols if q[1] < 0]
    if neg:
        # если есть отрицательный Q2 — это и есть "локоть вниз"
        return neg[0]
    # fallback
    sols.sort(key=lambda q: abs(q[1]), reverse=True)
    return sols[0]

def fk_points(q, L1, L2):
    """Возвращает точки p0,p1,p2 и psi (для рисования)."""
    q1, q2, q3 = q
    p0 = np.array([0.0, 0.0])
    p1 = np.array([L1 * math.cos(q1), L1 * math.sin(q1)])
    p2 = np.array([p1[0] + L2 * math.cos(q1 + q2),
                   p1[1] + L2 * math.sin(q1 + q2)])
    psi = wrap_pi(q1 + q2 + q3)
    return p0, p1, p2, psi

# ============================================================
#                 ЧИСЛЕННЫЕ ПРОИЗВОДНЫЕ
# ============================================================
def finite_diff(y, dt):
    """Производная через центральные разности внутри и односторонние по краям."""
    y = np.asarray(y, dtype=float)
    dy = np.zeros_like(y)
    dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * dt)
    dy[0] = (y[1] - y[0]) / dt
    dy[-1] = (y[-1] - y[-2]) / dt
    return dy

# ============================================================
#                 ОСНОВНАЯ ПРОГРАММА
# ============================================================
def main():
    # ---- Масштабирование ----
    L1s, L2s = L1 * SCALE, L2 * SCALE
    xs, ys = x_start * SCALE, y_start * SCALE
    xe, ye = x_end * SCALE, y_end * SCALE

    psi_s = deg2rad(psi_start_deg)
    psi_e_raw = deg2rad(psi_end_deg)
    # "разворачиваем" psi_end относительно psi_start (чтобы не было лишних 360°)
    psi_e = psi_s + ang_diff(psi_s, psi_e_raw)

    # ---- IK старт/финиш (одна и та же логика: выбираем "локоть вниз") ----
    sols_s = ik_solutions(xs, ys, psi_s, L1s, L2s)
    sols_e = ik_solutions(xe, ye, psi_e, L1s, L2s)

    q_start = choose_elbow_down(sols_s)
    q_end_raw = choose_elbow_down(sols_e)

    # ---- делаем конечные углы согласованными (минимальный переход) ----
    dq = np.array([ang_diff(q_start[i], q_end_raw[i]) for i in range(3)])
    q_end = q_start + dq  # "развернутый" конечный, чтобы интерполяция шла красиво

    print("=== Контрольные углы (градусы) ===")
    print("Start [Q1,Q2,Q3] =", [round(float(rad2deg(a)), 3) for a in q_start])
    print("End   [Q1,Q2,Q3] =", [round(float(rad2deg(a)), 3) for a in q_end])

    # ---- Время движения: S / v ----
    S = math.sqrt((xe - xs)**2 + (ye - ys)**2)
    T = S / v
    N = max(2, int(math.ceil(T / dt)) + 1)
    t = np.linspace(0.0, T, N)

    # ---- Линейная интерполяция в Q-space ----
    Q = q_start[None, :] + (t[:, None] / T) * dq[None, :]

    # ---- Скорости/ускорения (численно) ----
    Qd = np.vstack([finite_diff(Q[:, i], dt) for i in range(3)]).T
    Qdd = np.vstack([finite_diff(Qd[:, i], dt) for i in range(3)]).T

    # ---- Траектория конца манипулятора ----
    P2 = np.zeros((N, 2))
    for k in range(N):
        _, _, p2, _ = fk_points(Q[k], L1s, L2s)
        P2[k] = p2

    # ============================================================
    #                       ГРАФИКИ
    # ============================================================
    # XY
    plt.figure()
    plt.plot(P2[:, 0], P2[:, 1])
    plt.scatter([xs, xe], [ys, ye])
    plt.axis("equal")
    plt.title("Траектория захвата (XY)")
    plt.xlabel("x")
    plt.ylabel("y")

    # Q(t) в градусах
    plt.figure()
    plt.plot(t, np.degrees(Q[:, 0]), label="Q1 (deg)")
    plt.plot(t, np.degrees(Q[:, 1]), label="Q2 (deg)")
    plt.plot(t, np.degrees(Q[:, 2]), label="Q3 (deg)")
    plt.title("Кути Q(t)")
    plt.xlabel("t (s)")
    plt.ylabel("deg")
    plt.legend()

    # Qdot(t) в deg/s
    plt.figure()
    plt.plot(t, np.degrees(Qd[:, 0]), label="Q1dot (deg/s)")
    plt.plot(t, np.degrees(Qd[:, 1]), label="Q2dot (deg/s)")
    plt.plot(t, np.degrees(Qd[:, 2]), label="Q3dot (deg/s)")
    plt.title("Швидкості Q̇(t)")
    plt.xlabel("t (s)")
    plt.ylabel("deg/s")
    plt.legend()

    # Qddot(t) в deg/s^2
    plt.figure()
    plt.plot(t, np.degrees(Qdd[:, 0]), label="Q1ddot (deg/s^2)")
    plt.plot(t, np.degrees(Qdd[:, 1]), label="Q2ddot (deg/s^2)")
    plt.plot(t, np.degrees(Qdd[:, 2]), label="Q3ddot (deg/s^2)")
    plt.title("Прискорення Q̈(t)")
    plt.xlabel("t (s)")
    plt.ylabel("deg/s^2")
    plt.legend()

    # ============================================================
    #                       АНИМАЦИЯ
    # ============================================================
    fig, ax = plt.subplots()
    ax.set_aspect("equal", adjustable="box")
    margin = (L1s + L2s) * 0.25
    ax.set_xlim(-(L1s + L2s + margin), (L1s + L2s + margin))
    ax.set_ylim(-(L1s + L2s + margin), (L1s + L2s + margin))
    ax.set_title("Анімація руху маніпулятора")

    line, = ax.plot([], [], lw=3)
    path, = ax.plot([], [], lw=1)
    pt, = ax.plot([], [], marker="o")

    def init():
        line.set_data([], [])
        path.set_data([], [])
        pt.set_data([], [])
        return line, path, pt

    def update(frame):
        q = Q[frame]
        p0, p1, p2, _ = fk_points(q, L1s, L2s)
        line.set_data([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]])
        path.set_data(P2[:frame+1, 0], P2[:frame+1, 1])
        pt.set_data([p2[0]], [p2[1]])
        return line, path, pt

    ani = FuncAnimation(fig, update, frames=N, init_func=init, blit=True, interval=int(dt*1000))

    # ============================================================
    #              СОХРАНЕНИЕ ГРАФИКОВ + CSV
    # ============================================================
    if SAVE_FIGURES:
        for num in plt.get_fignums():
            f = plt.figure(num)
            f.savefig(f"figure_{num}.png", dpi=FIG_DPI, bbox_inches="tight")
        print("PNG сохранены: figure_*.png")

    if SAVE_CSV:
        # CSV: t, Q(rad), Q(deg), Qd(rad/s), Qd(deg/s), Qdd(rad/s2), Qdd(deg/s2)
        data = np.column_stack([
            t,
            Q[:, 0], Q[:, 1], Q[:, 2],
            np.degrees(Q[:, 0]), np.degrees(Q[:, 1]), np.degrees(Q[:, 2]),
            Qd[:, 0], Qd[:, 1], Qd[:, 2],
            np.degrees(Qd[:, 0]), np.degrees(Qd[:, 1]), np.degrees(Qd[:, 2]),
            Qdd[:, 0], Qdd[:, 1], Qdd[:, 2],
            np.degrees(Qdd[:, 0]), np.degrees(Qdd[:, 1]), np.degrees(Qdd[:, 2]),
        ])
        header = (
            "t,"
            "Q1_rad,Q2_rad,Q3_rad,Q1_deg,Q2_deg,Q3_deg,"
            "Q1d_rad_s,Q2d_rad_s,Q3d_rad_s,Q1d_deg_s,Q2d_deg_s,Q3d_deg_s,"
            "Q1dd_rad_s2,Q2dd_rad_s2,Q3dd_rad_s2,Q1dd_deg_s2,Q2dd_deg_s2,Q3dd_deg_s2"
        )
        np.savetxt(CSV_NAME, data, delimiter=",", header=header, comments="", fmt="%.10f")
        print(f"CSV сохранен: {CSV_NAME}")

    plt.show()


if __name__ == "__main__":
    main()
