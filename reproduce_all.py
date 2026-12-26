import sys
import numpy as np
import scipy
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear

# Cau hinh xuat PDF chuan (khac phuc loi mat dau ')' sau math text)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"

print(
    f"Python {sys.version.split()[0]}, NumPy {np.__version__}, "
    f"SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}"
)


def proj_box(x, lb, ub):
    return np.clip(x, lb, ub)


def proj_ball_w(x, R, w):
    nrm = np.sqrt(np.sum(w * x * x))
    return x.copy() if nrm <= R else x * (R / nrm)


def proj_halfspace(x, a, b, w=None, tol_a=1e-10):
    if w is None:
        if np.linalg.norm(a) <= tol_a:
            return x.copy()
        val = np.dot(a, x)
        if val <= b:
            return x.copy()
        return x - ((val - b) / np.dot(a, a)) * a
    nrm_a = np.sqrt(np.sum(w * a * a))
    if nrm_a <= tol_a:
        return x.copy()
    val = np.sum(w * a * x)
    if val <= b:
        return x.copy()
    return x - ((val - b) / (nrm_a ** 2)) * a


def proj_l1_ball(v, s):
    if s <= 0:
        return np.zeros_like(v)
    if np.sum(np.abs(v)) <= s:
        return v.copy()
    u = np.sort(np.abs(v))[::-1]
    cssv = np.cumsum(u)
    ind = np.arange(1, len(u) + 1)
    rho = ind[u - (cssv - s) / ind > 0][-1]
    theta = (cssv[rho - 1] - s) / float(rho)
    return np.sign(v) * np.maximum(np.abs(v) - theta, 0.0)


def solve_qp_box_exact(H, c, lb, ub):
    L = np.linalg.cholesky(H)
    res = lsq_linear(
        L.T, -np.linalg.solve(L, c), bounds=(lb, ub), method="bvls", tol=1e-14
    )
    g = H @ res.x + c
    kkt = np.linalg.norm(res.x - np.clip(res.x - g, lb, ub), np.inf)
    return res.x, kkt


def solve_qp_hs(s, tau, grad_t, Q_mat, t, a_hs, b_hs, tol_a=1e-10):
    H = np.eye(len(s)) + 2.0 * tau * Q_mat
    c = tau * (grad_t - 2.0 * Q_mat @ t) - s
    y_unc = np.linalg.solve(H, -c)
    if np.linalg.norm(a_hs) <= tol_a:
        return y_unc
    if np.dot(a_hs, y_unc) <= b_hs:
        return y_unc
    H_inv_a = np.linalg.solve(H, a_hs)
    return y_unc - ((np.dot(a_hs, y_unc) - b_hs) / np.dot(a_hs, H_inv_a)) * H_inv_a


def make_spd(n, seed, min_eig=0.5):
    rng = np.random.RandomState(seed)
    B = rng.randn(n, n)
    return (B.T @ B) / n + min_eig * np.eye(n)


def check_thm2(theta, eta, zeta, rho=0.5, mu0=0.4, chi=0.9):
    Sc = rho / (1.0 - rho) + 1.0 + 4.0 / (1.0 - mu0)
    if zeta >= 1.0 + chi / Sc:
        return False, -1.0, None, 0.0, 0.0
    nu = (chi / Sc + 1.0 - zeta) / zeta
    S = theta + eta
    if S >= 1.0:
        return False, -1.0, None, 0.0, 0.0
    best_margin, best_eps, best_C, best_AB = -1e9, None, 0.0, 0.0
    for eps in np.logspace(-2, 2, 2000):
        C = nu / (1.0 + eps * S)
        A = (1.0 + theta) * S + nu * theta / eps
        B = eta * (2.0 + S) + nu * eta / eps
        m = C - (A + B)
        if m > best_margin:
            best_margin, best_eps, best_C, best_AB = m, eps, C, A + B
    return best_margin > 0, best_margin, best_eps, best_C, best_AB


def run_ex1():
    rng = np.random.RandomState(2026)
    n0, ns, lb, ub = 10, [6, 8, 5], 0.0, 5.0
    N = len(ns)
    Q0 = make_spd(n0, 10, 0.2) * 0.4
    P0 = Q0 + make_spd(n0, 11, 0.6) * 0.6
    x_star = np.ones(n0) * 1.5
    q0 = -(P0 + Q0) @ x_star
    Qs, Ps, As, qs = [], [], [], []
    for i, ni in enumerate(ns):
        Qi = make_spd(ni, 20 + 2 * i, 0.2) * 0.4
        Pi = Qi + make_spd(ni, 21 + 2 * i, 0.6) * 0.6
        Ai = rng.uniform(0.05, 0.5, (ni, n0))
        mv = np.max(Ai @ x_star)
        if mv > 4.5:
            Ai = Ai * (4.0 / mv)
        qi = -(Pi + Qi) @ (Ai @ x_star)
        Qs.append(Qi)
        Ps.append(Pi)
        As.append(Ai)
        qs.append(qi)
    A_norms = [np.linalg.norm(A, 2) for A in As]
    kappa = np.min(np.linalg.eigvalsh(P0 - Q0))
    c_lip = 0.5 * np.linalg.norm(P0 - Q0, 2)
    print(
        f"\n=== EXAMPLE 1 === ||A_i||={[round(float(a), 4) for a in A_norms]}, "
        f"kappa={kappa:.4f}, c1=c2={c_lip:.4f}"
    )

    def f(x, y):
        return np.dot(P0 @ x + Q0 @ y + q0, y - x)

    def grad_f2(x, y):
        return 2.0 * (Q0 @ y) + (P0 - Q0) @ x + q0

    def Fi(i, u, v):
        return np.dot(Ps[i] @ u + Qs[i] @ v + qs[i], v - u)

    def grad_Fi2(i, u, v):
        return 2.0 * (Qs[i] @ v) + (Ps[i] - Qs[i]) @ u + qs[i]

    def solve(
        theta=0.0,
        eta=0.0,
        coupled=True,
        nonmono=True,
        zeta=1.0,
        known=False,
        rho=0.7,
        visc=False,
        halpern=False,
        tol=1e-6,
        max_iter=500,
    ):
        lam, taus = 0.5, [0.5] * N
        mu0, mui, omega, gamma_max = 0.4, 0.4, np.ones(N) / N, 2.0
        x_m2 = np.linspace(0.2, 4.2, n0)
        x_m1 = np.linspace(4.0, 0.5, n0)
        x_curr = np.linspace(0.5, 4.5, n0)
        errs, max_kkt = [], 0.0
        for n in range(1, max_iter + 1):
            sig = 1.0 / ((n + 1.0) ** 2) if nonmono else 0.0
            if visc or halpern:
                alpha_n = 1.0 / (1000.0 * (n + 2.0))
                eps1 = eps2 = 100.0 / ((n + 2.0) ** 2)
                d1 = np.linalg.norm(x_curr - x_m1)
                d2 = np.linalg.norm(x_m1 - x_m2)
                th = min(abs(theta), eps1 / d1) if d1 > 0 else abs(theta)
                et = (
                    np.sign(eta) * min(abs(eta), eps2 / d2)
                    if (d2 > 0 and eta != 0)
                    else eta
                )
            else:
                th, et = theta, eta
            w_n = x_curr + th * (x_curr - x_m1) + et * (x_m1 - x_m2)
            u_list, Aw_list, taus_next = [], [], []
            for i in range(N):
                Aw = As[i] @ w_n
                s = proj_box(Aw, lb, ub)
                H = np.eye(len(s)) + 2.0 * taus[i] * Qs[i]
                c = taus[i] * ((Ps[i] - Qs[i]) @ s + qs[i]) - s
                t, kkt = solve_qp_box_exact(H, c, lb, ub)
                max_kkt = max(max_kkt, kkt)
                a_F = s - taus[i] * grad_Fi2(i, s, t) - t
                u = solve_qp_hs(
                    s, taus[i], (Ps[i] + Qs[i]) @ t + qs[i], Qs[i], t, a_F, np.dot(a_F, t)
                )
                D = Fi(i, s, u) - Fi(i, s, t) - Fi(i, t, u)
                num = mui * (np.sum((s - t) ** 2) + np.sum((t - u) ** 2))
                taus_next.append(
                    min(taus[i] + sig, num / (2.0 * D)) if D > 0 else taus[i] + sig
                )
                u_list.append(u)
                Aw_list.append(Aw)
            if coupled:
                d_n, num_g = np.zeros(n0), 0.0
                for i in range(N):
                    diff = u_list[i] - Aw_list[i]
                    d_n += omega[i] * (As[i].T @ diff)
                    num_g += omega[i] * np.dot(diff, diff)
                ns_d = np.dot(d_n, d_n)
                gam = min(gamma_max, rho * num_g / ns_d) if ns_d > 1e-30 else gamma_max
                r_n = w_n + gam * d_n
            else:
                d_sum = np.zeros(n0)
                for i in range(N):
                    diff = u_list[i] - Aw_list[i]
                    ATd = As[i].T @ diff
                    ns_i = np.dot(ATd, ATd)
                    gam_i = (
                        0.5 / (A_norms[i] ** 2)
                        if known
                        else (
                            min(gamma_max, rho * np.dot(diff, diff) / ns_i)
                            if ns_i > 1e-30
                            else 0.0
                        )
                    )
                    d_sum += omega[i] * gam_i * ATd
                r_n = w_n + d_sum
            rt_n = proj_box(r_n, lb, ub)
            H0 = np.eye(n0) + 2.0 * lam * Q0
            c0 = lam * ((P0 - Q0) @ rt_n + q0) - rt_n
            y_n, kkt0 = solve_qp_box_exact(H0, c0, lb, ub)
            max_kkt = max(max_kkt, kkt0)
            a_f = rt_n - lam * grad_f2(rt_n, y_n) - y_n
            z_n = solve_qp_hs(
                rt_n, lam, (P0 + Q0) @ y_n + q0, Q0, y_n, a_f, np.dot(a_f, y_n)
            )
            D0 = f(rt_n, z_n) - f(rt_n, y_n) - f(y_n, z_n)
            num0 = mu0 * (np.sum((rt_n - y_n) ** 2) + np.sum((y_n - z_n) ** 2))
            lam_next = min(lam + sig, num0 / (2.0 * D0)) if D0 > 0 else lam + sig
            if halpern:
                x_next = (1.0 - alpha_n - 0.8) * w_n + 0.8 * z_n
            elif visc:
                v_n = (1.0 - zeta) * w_n + zeta * z_n
                x_next = alpha_n * (0.2 * x_curr) + (1.0 - alpha_n) * v_n
            else:
                x_next = (1.0 - zeta) * w_n + zeta * z_n
            errs.append(np.linalg.norm(x_next - x_star))
            x_m2, x_m1, x_curr, lam, taus = x_m1, x_curr, x_next, lam_next, taus_next
            if errs[-1] < tol:
                break
        return errs, max_kkt

    configs = [
        ("No-in, mono, known ||A_i||", dict(coupled=False, nonmono=False, known=True)),
        ("No-in, mono, indiv self-adp", dict(coupled=False, nonmono=False, known=False)),
        ("No-in, nonmono, indiv self-adp", dict(coupled=False, nonmono=True, known=False)),
        ("No-in, mono, coupled", dict(coupled=True, nonmono=False)),
        ("No-in, nonmono, coupled", dict(coupled=True, nonmono=True)),
        ("No-in, nonmono, coupled (rho=0.5)", dict(coupled=True, nonmono=True, rho=0.5)),
        ("Cert Thm2 (0.03,+0.01,rho=0.5,z=1.0)", dict(theta=0.03, eta=0.01, rho=0.5, zeta=1.0)),
        ("Single(0.5), nonmono, indiv", dict(theta=0.5, coupled=False, nonmono=True)),
        ("Single(0.5), nonmono, coupled, z=1.0", dict(theta=0.5, coupled=True, nonmono=True, zeta=1.0)),
        ("Double(0.5,+0.15), nonmono, coupled", dict(theta=0.5, eta=0.15, coupled=True, nonmono=True)),
        ("Double(0.5,-0.15), nonmono, coupled", dict(theta=0.5, eta=-0.15, coupled=True, nonmono=True)),
        ("Single(0.5), nonmono, coupled, z=1.07", dict(theta=0.5, coupled=True, nonmono=True, zeta=1.07)),
        ("Single(0.5), nonmono, coupled, z=0.8", dict(theta=0.5, coupled=True, nonmono=True, zeta=0.8)),
        ("Alg1 single visc", dict(theta=0.5, coupled=True, nonmono=True, visc=True)),
        ("Mebawondu-type visc", dict(theta=0.5, eta=-0.15, coupled=False, nonmono=False, visc=True)),
        ("Iyiola-type Halpern", dict(theta=0.5, coupled=False, nonmono=True, halpern=True)),
        ("Known-norm visc", dict(coupled=False, nonmono=False, known=True, visc=True)),
    ]
    results = {}
    for name, kw in configs:
        e, kkt = solve(**kw)
        results[name] = e
        print(f"  {name:38s} | It={len(e):3d} | err={e[-1]:.2e} | maxKKT={kkt:.2e}")

    plt.figure(figsize=(7.2, 4.6))
    plot_items = [
        ("Double(0.5,-0.15), nonmono, coupled", r"Double $(\theta=0.5,\ \eta=-0.15)$, coupled, nm", "-"),
        ("Single(0.5), nonmono, coupled, z=1.07", r"Single $(\theta=0.5)$, coupled, nm, $\zeta=1.07$", "--"),
        ("Single(0.5), nonmono, coupled, z=1.0", r"Single $(\theta=0.5)$, coupled, nm, $\zeta=1.0$", "-."),
        ("No-in, nonmono, coupled", "No inertia, coupled, nm", ":"),
        ("No-in, mono, known ||A_i||", r"No inertia, mono., known $\|A_i\|$", (0, (3, 1, 1, 1))),
    ]
    for key, lbl, ls in plot_items:
        e = results[key]
        plt.semilogy(
            range(1, len(e) + 1),
            e,
            linestyle=ls,
            linewidth=1.8,
            marker="o",
            markersize=4,
            markevery=[len(e) - 1],
            label=f"{lbl} ({len(e)} it.)",
        )
    plt.xlabel(r"Iteration $(n)$")
    plt.ylabel(r"$\|x_n - x^*\|$")
    plt.title(r"Example 1: Nash-Cournot SPEPMOS ($\alpha_n = 0$, exact BVLS QP)")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("ex1_v2.pdf", format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close()


def run_ex2():
    rng = np.random.RandomState(2026)
    n0, ns = 20, [15, 12, 18, 10]
    N = len(ns)
    x_star = np.linspace(0.5, 1.5, n0)
    M0 = make_spd(n0, 100, 0.5)
    Ms = [make_spd(ni, 101 + i, 0.5) for i, ni in enumerate(ns)]
    scales = [0.2, 1.0, 3.0, 0.5]
    As = [scales[i] * rng.randn(ni, n0) / np.sqrt(n0) for i, ni in enumerate(ns)]
    A_norms = [np.linalg.norm(A, 2) for A in As]
    z_stars = [A @ x_star for A in As]

    def Phi0(x):
        d = x - x_star
        return (np.exp(-np.dot(d, d)) + 0.1) * (M0 @ d)

    def Phi(i, u):
        d = u - z_stars[i]
        return (np.exp(-np.dot(d, d)) + 0.1) * (Ms[i] @ d)

    vals, vecs = np.linalg.eigh(M0)
    um = vecs[:, -1]
    xx, yy = x_star + 1.0 * um, x_star + 1.6 * um
    print(
        f"\n=== EXAMPLE 2 === ||A_i||={[round(float(a), 4) for a in A_norms]}, "
        f"max|z_i*|={[round(float(np.max(np.abs(z))), 3) for z in z_stars]}"
    )
    print(
        f"Non-mono check: lam_max(M0)={vals[-1]:.4f}, "
        f"<dPhi0,dx>={np.dot(Phi0(xx) - Phi0(yy), xx - yy):.6f}"
    )
    lb, ub, lbQ, ubQ = -3.0, 4.0, -12.0, 12.0

    for cfg in [
        (0.03, 0.01, 1.0, 0.5),
        (0.35, 0.0, 0.5, 0.5),
        (0.35, 0.0, 0.5, 0.7),
        (0.4, 0.0, 1.0, 0.7),
    ]:
        ok, mar, eps, C, AB = check_thm2(*cfg)
        print(
            f"  Thm2 check th={cfg[0]}, et={cfg[1]}, z={cfg[2]}, "
            f"rho={cfg[3]}: valid={ok}, margin={mar:.4f}"
        )

    def solve(
        theta=0.0,
        eta=0.0,
        coupled=True,
        nonmono=True,
        zeta=1.0,
        known=False,
        rho=0.7,
        visc=False,
        halpern=False,
        tol=1e-6,
        max_iter=1500,
        xinit=None,
    ):
        lam, taus = 0.5, [0.5] * N
        mu0, mui, omega, gamma_max = 0.4, 0.4, np.ones(N) / N, 5.0
        if xinit is None:
            x_m2 = -1.5 * np.ones(n0)
            x_m1 = -1.0 * np.ones(n0)
            x_curr = -0.5 * np.ones(n0)
        else:
            x_m2, x_m1, x_curr = xinit[0].copy(), xinit[1].copy(), xinit[2].copy()
        errs = []
        for n in range(1, max_iter + 1):
            sig = 1.0 / ((n + 1.0) ** 2) if nonmono else 0.0
            if visc or halpern:
                alpha_n = 1.0 / (1000.0 * (n + 2.0))
                eps1 = eps2 = 10.0 / ((n + 2.0) ** 2)
                d1 = np.linalg.norm(x_curr - x_m1)
                d2 = np.linalg.norm(x_m1 - x_m2)
                th = min(abs(theta), eps1 / d1) if d1 > 0 else abs(theta)
                et = (
                    np.sign(eta) * min(abs(eta), eps2 / d2)
                    if (d2 > 0 and eta != 0)
                    else eta
                )
            else:
                th, et = theta, eta
            w_n = x_curr + th * (x_curr - x_m1) + et * (x_m1 - x_m2)
            u_list, Aw_list, taus_next = [], [], []
            for i in range(N):
                Aw = As[i] @ w_n
                s = proj_box(Aw, lbQ, ubQ)
                gs = Phi(i, s)
                t = proj_box(s - taus[i] * gs, lbQ, ubQ)
                a_F = s - taus[i] * gs - t
                u = proj_halfspace(s - taus[i] * Phi(i, t), a_F, np.dot(a_F, t))
                D = np.dot(gs, u - t) - np.dot(Phi(i, t), u - t)
                num = mui * (np.sum((s - t) ** 2) + np.sum((t - u) ** 2))
                taus_next.append(
                    min(taus[i] + sig, num / (2.0 * D)) if D > 0 else taus[i] + sig
                )
                u_list.append(u)
                Aw_list.append(Aw)
            if coupled:
                d_n, num_g = np.zeros(n0), 0.0
                for i in range(N):
                    diff = u_list[i] - Aw_list[i]
                    d_n += omega[i] * (As[i].T @ diff)
                    num_g += omega[i] * np.dot(diff, diff)
                ns_d = np.dot(d_n, d_n)
                gam = min(gamma_max, rho * num_g / ns_d) if ns_d > 1e-30 else gamma_max
                r_n = w_n + gam * d_n
            else:
                d_sum = np.zeros(n0)
                for i in range(N):
                    diff = u_list[i] - Aw_list[i]
                    ATd = As[i].T @ diff
                    ns_i = np.dot(ATd, ATd)
                    gam_i = (
                        0.5 / (A_norms[i] ** 2)
                        if known
                        else (
                            min(gamma_max, rho * np.dot(diff, diff) / ns_i)
                            if ns_i > 1e-30
                            else 0.0
                        )
                    )
                    d_sum += omega[i] * gam_i * ATd
                r_n = w_n + d_sum
            rt_n = proj_box(r_n, lb, ub)
            vr = Phi0(rt_n)
            y_n = proj_box(rt_n - lam * vr, lb, ub)
            a_f = rt_n - lam * vr - y_n
            z_n = proj_halfspace(rt_n - lam * Phi0(y_n), a_f, np.dot(a_f, y_n))
            D0 = np.dot(vr, z_n - y_n) - np.dot(Phi0(y_n), z_n - y_n)
            num0 = mu0 * (np.sum((rt_n - y_n) ** 2) + np.sum((y_n - z_n) ** 2))
            lam_next = min(lam + sig, num0 / (2.0 * D0)) if D0 > 0 else lam + sig
            if halpern:
                x_next = (1.0 - alpha_n - 0.8) * w_n + 0.8 * z_n
            elif visc:
                v_n = (1.0 - zeta) * w_n + zeta * z_n
                x_next = alpha_n * (0.2 * x_curr) + (1.0 - alpha_n) * v_n
            else:
                x_next = (1.0 - zeta) * w_n + zeta * z_n
            errs.append(np.linalg.norm(x_next - x_star))
            x_m2, x_m1, x_curr, lam, taus = x_m1, x_curr, x_next, lam_next, taus_next
            if errs[-1] < tol:
                break
        return errs

    configs = [
        ("No-in, mono, known ||A_i||", dict(coupled=False, nonmono=False, known=True)),
        ("No-in, mono, indiv self-adp", dict(coupled=False, nonmono=False, known=False)),
        ("No-in, nonmono, indiv self-adp", dict(coupled=False, nonmono=True, known=False)),
        ("No-in, mono, coupled", dict(coupled=True, nonmono=False)),
        ("No-in, nonmono, coupled", dict(coupled=True, nonmono=True)),
        ("No-in, nonmono, coupled (rho=0.5)", dict(coupled=True, nonmono=True, rho=0.5)),
        ("Cert Thm2 (0.03,+0.01,rho=0.5,z=1.0)", dict(theta=0.03, eta=0.01, rho=0.5, zeta=1.0)),
        ("Cert Thm2 (0.35,0,rho=0.5,z=0.5)", dict(theta=0.35, eta=0.0, rho=0.5, zeta=0.5)),
        ("Cert Thm2 (0.35,0,rho=0.7,z=0.5)", dict(theta=0.35, eta=0.0, rho=0.7, zeta=0.5)),
        ("Single(0.4), nonmono, indiv", dict(theta=0.4, coupled=False, nonmono=True)),
        ("Single(0.4), nonmono, coupled, z=1.0", dict(theta=0.4, coupled=True, nonmono=True, zeta=1.0)),
        ("Double(0.4,+0.15), nonmono, coupled", dict(theta=0.4, eta=0.15, coupled=True, nonmono=True)),
        ("Double(0.4,-0.15), nonmono, coupled", dict(theta=0.4, eta=-0.15, coupled=True, nonmono=True)),
        ("Single(0.4), nonmono, coupled, z=0.8", dict(theta=0.4, coupled=True, nonmono=True, zeta=0.8)),
        ("Single(0.4), nonmono, coupled, z=1.07", dict(theta=0.4, coupled=True, nonmono=True, zeta=1.07)),
        ("Single(0.4), nonmono, coupled, z=1.5", dict(theta=0.4, coupled=True, nonmono=True, zeta=1.5)),
        ("Alg1 single(0.4) visc", dict(theta=0.4, coupled=True, nonmono=True, visc=True)),
        ("Alg1 double(0.4,+0.15) visc", dict(theta=0.4, eta=0.15, coupled=True, nonmono=True, visc=True)),
        ("Alg1 double(0.4,-0.15) visc", dict(theta=0.4, eta=-0.15, coupled=True, nonmono=True, visc=True)),
        ("Mebawondu-type visc", dict(theta=0.4, eta=-0.15, coupled=False, nonmono=False, visc=True)),
        ("Iyiola-type Halpern", dict(theta=0.4, coupled=False, nonmono=True, halpern=True)),
    ]
    results = {}
    for name, kw in configs:
        e = solve(**kw)
        results[name] = e
        print(f"  {name:38s} | It={len(e):4d} | err={e[-1]:.2e}")

    res50 = {k: [] for k in ["c_nm", "i_nm", "c_m", "th04_0", "th04_p15", "th04_m15"]}
    for sd in range(500, 550):
        rr = np.random.RandomState(sd)
        xi = [rr.uniform(-2, 3, n0) for _ in range(3)]
        res50["c_nm"].append(len(solve(xinit=xi)))
        res50["i_nm"].append(len(solve(coupled=False, xinit=xi)))
        res50["c_m"].append(len(solve(nonmono=False, xinit=xi)))
        res50["th04_0"].append(len(solve(theta=0.4, xinit=xi)))
        res50["th04_p15"].append(len(solve(theta=0.4, eta=0.15, xinit=xi)))
        res50["th04_m15"].append(len(solve(theta=0.4, eta=-0.15, xinit=xi)))
    print("  50 random inits:")
    for k, v in res50.items():
        print(f"    {k:10s}: mean={np.mean(v):.1f}, med={np.median(v):.1f}")
    print(f"    c_nm < i_nm: {sum(a < b for a, b in zip(res50['c_nm'], res50['i_nm']))}/50")
    print(f"    c_nm < c_m:  {sum(a < b for a, b in zip(res50['c_nm'], res50['c_m']))}/50")
    print(f"    +0.15 < 0:   {sum(a < b for a, b in zip(res50['th04_p15'], res50['th04_0']))}/50")
    print(f"    -0.15 < 0:   {sum(a < b for a, b in zip(res50['th04_m15'], res50['th04_0']))}/50")

    plt.figure(figsize=(7.2, 4.6))
    for key, lbl, ls in [
        ("Single(0.4), nonmono, coupled, z=1.5", r"Single $(\theta=0.4)$, coupled, nm, $\zeta=1.5$", "-"),
        ("Double(0.4,+0.15), nonmono, coupled", r"Double $(\theta=0.4,\ \eta=+0.15)$, coupled, nm", "--"),
        ("Single(0.4), nonmono, coupled, z=1.0", r"Single $(\theta=0.4)$, coupled, nm, $\zeta=1.0$", "-."),
        ("No-in, nonmono, coupled", "No inertia, coupled, nm", ":"),
        ("No-in, mono, known ||A_i||", r"No inertia, mono., known $\|A_i\|$", (0, (3, 1, 1, 1))),
    ]:
        e = results[key]
        plt.semilogy(
            range(1, len(e) + 1),
            e,
            linestyle=ls,
            linewidth=1.8,
            marker="o",
            markersize=4,
            markevery=[len(e) - 1],
            label=f"{lbl} ({len(e)} it.)",
        )
    plt.xlabel(r"Iteration $(n)$")
    plt.ylabel(r"$\|x_n - x^*\|$")
    plt.title(r"Example 2: Nonzero Pseudomonotone SPEPMOS $(N=4)$")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("ex2_v2.pdf", format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close()


def run_ex3():
    M = 100
    t = np.linspace(0.0, 1.0, M)
    dt = t[1] - t[0]
    w = np.ones(M) * dt
    w[0] *= 0.5
    w[-1] *= 0.5

    def norm_w(x):
        return np.sqrt(np.sum(w * x * x))

    def ip_w(x, y):
        return np.sum(w * x * y)

    K1 = np.zeros((M, M))
    for i in range(1, M):
        K1[i, 0] = 0.5 * dt
        for j in range(1, i):
            K1[i, j] = dt
        K1[i, i] = 0.5 * dt
    K1_adj = (K1.T * w[None, :]) / w[:, None]
    K2 = 0.5 * (t[:, None] + t[None, :]) * w[None, :]
    K2_adj = (K2.T * w[None, :]) / w[:, None]
    As, R = [(K1, K1_adj), (K2, K2_adj)], 1.0

    def op_norm(K, Ka):
        v = np.ones(M)
        v /= norm_w(v)
        for _ in range(50):
            v = Ka @ (K @ v)
            v /= norm_w(v)
        return np.sqrt(ip_w(K @ v, K @ v))

    A_norms = [op_norm(K, Ka) for K, Ka in As]
    x_star = 0.3 * np.sin(np.pi * t)
    z_stars = [K @ x_star for K, _ in As]

    def Phi0(x):
        d = x - x_star
        return (np.exp(-ip_w(d, d)) + 0.2) * d

    Phis = [lambda u, z=z_stars[0]: 1.2 * (u - z), lambda u, z=z_stars[1]: 1.5 * (u - z)]

    e_orth = np.cos(np.pi * t)
    e_orth /= norm_w(e_orth)
    print(f"\n=== EXAMPLE 3 === ||A_i||={[round(float(a), 4) for a in A_norms]}, ||x*||={norm_w(x_star):.4f}")
    print(
        "Non-mono check (x*+0.9e, x*+0.97e): "
        f"<dPhi0,dx>={ip_w(Phi0(x_star + 0.9 * e_orth) - Phi0(x_star + 0.97 * e_orth), -0.07 * e_orth):.6e}"
    )

    def solve(
        theta=0.0,
        eta=0.0,
        coupled=True,
        nonmono=True,
        zeta=1.0,
        known=False,
        rho=0.7,
        tol=1e-6,
        max_iter=500,
    ):
        lam, taus = 0.5, [0.5, 0.5]
        mu0, mui, omega, gamma_max = 0.4, 0.4, np.array([0.5, 0.5]), 2.0
        x_m2 = np.sin(np.pi * t) + 0.5 * np.cos(2 * np.pi * t)
        x_m1 = np.cos(np.pi * t) + 0.5 * t
        x_curr = t ** 2 + np.sin(2 * np.pi * t)
        errs = []
        for n in range(1, max_iter + 1):
            sig = 1.0 / ((n + 1.0) ** 2) if nonmono else 0.0
            w_n = x_curr + theta * (x_curr - x_m1) + eta * (x_m1 - x_m2)
            u_list, Aw_list, taus_next = [], [], []
            for i in range(2):
                K, _ = As[i]
                Aw = K @ w_n
                s = proj_ball_w(Aw, R, w)
                gs = Phis[i](s)
                tn = proj_ball_w(s - taus[i] * gs, R, w)
                a_F = s - taus[i] * gs - tn
                u = proj_halfspace(s - taus[i] * Phis[i](tn), a_F, ip_w(a_F, tn), w)
                D = ip_w(gs, u - tn) - ip_w(Phis[i](tn), u - tn)
                num = mui * (ip_w(s - tn, s - tn) + ip_w(tn - u, tn - u))
                taus_next.append(
                    min(taus[i] + sig, num / (2.0 * D)) if D > 0 else taus[i] + sig
                )
                u_list.append(u)
                Aw_list.append(Aw)
            if coupled:
                d_n, num_g = np.zeros(M), 0.0
                for i in range(2):
                    _, Ka = As[i]
                    diff = u_list[i] - Aw_list[i]
                    d_n += omega[i] * (Ka @ diff)
                    num_g += omega[i] * ip_w(diff, diff)
                ns_d = ip_w(d_n, d_n)
                gam = min(gamma_max, rho * num_g / ns_d) if ns_d > 1e-30 else gamma_max
                r_n = w_n + gam * d_n
            else:
                d_sum = np.zeros(M)
                for i in range(2):
                    _, Ka = As[i]
                    diff = u_list[i] - Aw_list[i]
                    ATd = Ka @ diff
                    gam_i = (
                        0.5 / (A_norms[i] ** 2)
                        if known
                        else (
                            min(gamma_max, rho * ip_w(diff, diff) / ip_w(ATd, ATd))
                            if ip_w(ATd, ATd) > 1e-30
                            else 0.0
                        )
                    )
                    d_sum += omega[i] * gam_i * ATd
                r_n = w_n + d_sum
            rt_n = proj_ball_w(r_n, R, w)
            vr = Phi0(rt_n)
            yn = proj_ball_w(rt_n - lam * vr, R, w)
            a_f = rt_n - lam * vr - yn
            zn = proj_halfspace(rt_n - lam * Phi0(yn), a_f, ip_w(a_f, yn), w)
            D0 = ip_w(vr, zn - yn) - ip_w(Phi0(yn), zn - yn)
            num0 = mu0 * (ip_w(rt_n - yn, rt_n - yn) + ip_w(yn - zn, yn - zn))
            lam_next = min(lam + sig, num0 / (2.0 * D0)) if D0 > 0 else lam + sig
            x_next = (1.0 - zeta) * w_n + zeta * zn
            errs.append(norm_w(x_next - x_star))
            x_m2, x_m1, x_curr, lam, taus = x_m1, x_curr, x_next, lam_next, taus_next
            if errs[-1] < tol:
                break
        return errs

    configs = [
        ("No-in, mono, known ||A_i||", dict(coupled=False, nonmono=False, known=True)),
        ("No-in, mono, indiv self-adp", dict(coupled=False, nonmono=False)),
        ("No-in, nonmono, indiv self-adp", dict(coupled=False, nonmono=True)),
        ("No-in, mono, coupled", dict(coupled=True, nonmono=False)),
        ("No-in, nonmono, coupled", dict(coupled=True, nonmono=True)),
        ("Single(0.4), nonmono, indiv", dict(theta=0.4, coupled=False, nonmono=True)),
        ("Single(0.4), nonmono, coupled, z=1.0", dict(theta=0.4, coupled=True, nonmono=True, zeta=1.0)),
        ("Double(0.4,+0.15), nonmono, coupled", dict(theta=0.4, eta=0.15, coupled=True, nonmono=True)),
        ("Double(0.4,-0.15), nonmono, coupled", dict(theta=0.4, eta=-0.15, coupled=True, nonmono=True)),
        ("Single(0.4), nonmono, coupled, z=1.07", dict(theta=0.4, coupled=True, nonmono=True, zeta=1.07)),
        ("Single(0.4), nonmono, coupled, z=0.8", dict(theta=0.4, coupled=True, nonmono=True, zeta=0.8)),
    ]
    results = {}
    for name, kw in configs:
        e = solve(**kw)
        results[name] = e
        print(f"  {name:38s} | It={len(e):3d} | err={e[-1]:.2e}")

    plt.figure(figsize=(7.2, 4.6))
    for key, lbl, ls in [
        ("Single(0.4), nonmono, coupled, z=1.0", r"Single $(\theta=0.4)$, coupled, nm, $\zeta=1.0$", "-"),
        ("Single(0.4), nonmono, coupled, z=1.07", r"Single $(\theta=0.4)$, coupled, nm, $\zeta=1.07$", "--"),
        ("Double(0.4,-0.15), nonmono, coupled", r"Double $(\theta=0.4,\ \eta=-0.15)$, coupled, nm", "-."),
        ("No-in, nonmono, coupled", "No inertia, coupled, nm", ":"),
    ]:
        e = results[key]
        plt.semilogy(
            range(1, len(e) + 1),
            e,
            linestyle=ls,
            linewidth=1.8,
            marker="o",
            markersize=4,
            markevery=[len(e) - 1],
            label=f"{lbl} ({len(e)} it.)",
        )
    plt.xlabel(r"Iteration $(n)$")
    plt.ylabel(r"$\|x_n - x^*\|_{L^2}$")
    plt.title(r"Example 3: Nonzero Shifted $L^2([0,1])$ SPEPMOS")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("ex3_v2.pdf", format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close()


def run_ex4():
    def run_dataset(seed, max_iter=2000, tol=1e-4):
        rng = np.random.RandomState(seed)
        n0, k_sparse = 256, 12
        x_true = np.zeros(n0)
        idx = rng.choice(n0, k_sparse, replace=False)
        x_true[idx] = rng.choice([-1.0, 1.0], k_sparse) * rng.uniform(0.6, 1.4, k_sparse)
        l1_radius = np.sum(np.abs(x_true))
        ms, scales = [60, 80, 100], [0.5, 1.0, 3.0]
        N = len(ms)
        As = [scales[i] * rng.randn(ms[i], n0) / np.sqrt(ms[i]) for i in range(N)]
        A_norms = [np.linalg.norm(A, 2) for A in As]
        bs = [A @ x_true for A in As]

        def solve(theta=0.0, eta=0.0, coupled=True, known=False, zeta=1.0, rho=0.7):
            omega, gamma_max = np.ones(N) / N, 10.0
            x_m2, x_m1, x_curr = np.zeros(n0), np.zeros(n0), np.zeros(n0)
            errs = []
            for n in range(1, max_iter + 1):
                w_n = x_curr + theta * (x_curr - x_m1) + eta * (x_m1 - x_m2)
                Aw_list = [As[i] @ w_n for i in range(N)]
                if coupled:
                    d_n, num_g = np.zeros(n0), 0.0
                    for i in range(N):
                        diff = bs[i] - Aw_list[i]
                        d_n += omega[i] * (As[i].T @ diff)
                        num_g += omega[i] * np.dot(diff, diff)
                    gam = (
                        min(gamma_max, rho * num_g / np.dot(d_n, d_n))
                        if np.dot(d_n, d_n) > 1e-30
                        else gamma_max
                    )
                    r_n = w_n + gam * d_n
                else:
                    d_sum = np.zeros(n0)
                    for i in range(N):
                        diff = bs[i] - Aw_list[i]
                        ATd = As[i].T @ diff
                        if known:
                            gam_i = 0.5 / (A_norms[i] ** 2)
                        else:
                            ns_i = np.dot(ATd, ATd)
                            gam_i = (
                                min(gamma_max, rho * np.dot(diff, diff) / ns_i)
                                if ns_i > 1e-30
                                else 0.0
                            )
                        d_sum += omega[i] * gam_i * ATd
                    r_n = w_n + d_sum
                z_n = proj_l1_ball(r_n, l1_radius)
                x_next = (1.0 - zeta) * w_n + zeta * z_n
                rel = np.linalg.norm(x_next - x_true) / np.linalg.norm(x_true)
                errs.append(rel)
                x_m2, x_m1, x_curr = x_m1, x_curr, x_next
                if rel < tol:
                    break
            return errs

        cfgs = {
            "No-in, known ||A_i||": dict(coupled=False, known=True),
            "No-in, indiv self-adp": dict(coupled=False, known=False),
            "No-in, coupled": dict(coupled=True),
            "Single(0.5), indiv, z=1.0": dict(theta=0.5, coupled=False, zeta=1.0),
            "Single(0.5), coupled, z=1.0": dict(theta=0.5, coupled=True, zeta=1.0),
            "Double(0.5,+0.15), coupled, z=1.0": dict(theta=0.5, eta=0.15, coupled=True, zeta=1.0),
            "Double(0.5,-0.15), coupled, z=1.0": dict(theta=0.5, eta=-0.15, coupled=True, zeta=1.0),
            "Single(0.5), coupled, z=0.8": dict(theta=0.5, coupled=True, zeta=0.8),
            "Single(0.5), coupled, z=1.05": dict(theta=0.5, coupled=True, zeta=1.05),
            "Single(0.5), coupled, z=1.5": dict(theta=0.5, coupled=True, zeta=1.5),
        }
        return {k: solve(**v) for k, v in cfgs.items()}, A_norms

    res0, An0 = run_dataset(2026)
    print(f"\n=== EXAMPLE 4 (seed=2026) === ||A_i||={[round(float(a), 3) for a in An0]}")
    for k, e in res0.items():
        print(f"  {k:38s} | It={len(e):4d} | rel={e[-1]:.2e}")

    print("\n=== EXAMPLE 4 MULTI-SEED (20 datasets: seeds 2026..2045) ===")
    all_its = {k: [] for k in res0.keys()}
    for sd in range(2026, 2046):
        r, _ = run_dataset(sd)
        for k, e in r.items():
            all_its[k].append(len(e))
    for k, vals in all_its.items():
        arr = np.array(vals)
        print(
            f"  {k:38s} | med={np.median(arr):5.1f} | "
            f"mean={np.mean(arr):5.1f} | [{arr.min():3d},{arr.max():3d}]"
        )
    for a, b in [
        ("Double(0.5,+0.15), coupled, z=1.0", "Single(0.5), coupled, z=1.0"),
        ("Single(0.5), coupled, z=0.8", "Single(0.5), coupled, z=1.0"),
        ("Single(0.5), coupled, z=1.0", "Single(0.5), indiv, z=1.0"),
        ("No-in, coupled", "No-in, indiv self-adp"),
        ("No-in, indiv self-adp", "No-in, known ||A_i||"),
        ("Double(0.5,+0.15), coupled, z=1.0", "No-in, known ||A_i||"),
    ]:
        aa, bb = np.array(all_its[a]), np.array(all_its[b])
        print(f"  wins ({a} < {b}): {np.sum(aa < bb)}/20 (ties: {np.sum(aa == bb)})")

    plt.figure(figsize=(7.2, 4.6))
    for key, lbl, ls in [
        ("Double(0.5,+0.15), coupled, z=1.0", r"Double $(\theta=0.5,\ \eta=+0.15)$, coupled", "-"),
        ("Single(0.5), coupled, z=0.8", r"Single $(\theta=0.5)$, coupled, $\zeta=0.8$", "--"),
        ("Single(0.5), coupled, z=1.0", r"Single $(\theta=0.5)$, coupled, $\zeta=1.0$", "-."),
        ("No-in, coupled", "No inertia, coupled", ":"),
        ("No-in, indiv self-adp", "No inertia, indiv. self-adp.", (0, (3, 1, 1, 1))),
        ("No-in, known ||A_i||", r"No inertia, known $\|A_i\|$", (0, (5, 2))),
    ]:
        e = res0[key]
        plt.semilogy(
            range(1, len(e) + 1),
            e,
            linestyle=ls,
            linewidth=1.8,
            marker="o",
            markersize=4,
            markevery=[len(e) - 1],
            label=f"{lbl} ({len(e)} it.)",
        )
    plt.xlabel(r"Iteration $(n)$")
    plt.ylabel(r"$\|x_n - x_{\mathrm{true}}\|/\|x_{\mathrm{true}}\|$")
    plt.title("Example 4: Sparse Signal Recovery (seed 2026, n=256, k=12, N=3)")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(fontsize=8.2)
    plt.tight_layout()
    plt.savefig("ex4_signal.pdf", format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close()


if __name__ == "__main__":
    run_ex1()
    run_ex2()
    run_ex3()
    run_ex4()
    print("\nDone! Saved ex1_v2.pdf, ex2_v2.pdf, ex3_v2.pdf, ex4_signal.pdf")
