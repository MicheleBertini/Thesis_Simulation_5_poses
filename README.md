

"""
Sparse pose-graph estimation on SE(2) with 5 nodes, heteroscedastic noise,
directed incomplete measurement graph, anchored MLE, Fisher Information Matrix,
and Monte Carlo validation of CRB (anchored and quotient).

This version prints the main numerical objects before the related plots:
- T_true, T_ij_true
- injected noise xi_ij
- noisy measurements H_ij
- anchored MLE poses T_MLE and T_ij_MLE
- relative errors per edge and per component
- Fisher matrix at truth, its eigenvalues (showing 6 zeros)
- Monte Carlo summaries per m for anchored and quotient:
  eigenvalues of Sym(Cov - CRB), minimum eigenvalue, trace(Cov), trace(CRB)
- Anchored: || Cov_emp - CRB || (matrix norm, all directions) vs m
- Quotient:  || Cov_emp   - CRB || (matrix norm, all directions) vs m
Expected to decay toward 0 as m increases.

Author: Michele Bertini
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.optimize import minimize


# ===========================
# Configuration
# ===========================

RNG_SEED = 7
M_DEMO = 1                       # one noisy measurement per directed edge for the demo plots
M_VALUES = [1, 2, 5, 10, 20, 50, 100, 150]
N_MC = 60

PRINT_PREC = 6
ZERO_EIG_TOL = 1e-9


# ===========================
# SE(2) utilities
# ===========================

def rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])

def T_from_params(theta: float, tx: float, ty: float) -> np.ndarray:
    T = np.eye(3)
    T[:2, :2] = rot2(theta)
    T[:2, 2] = [tx, ty]
    return T

def inv_se2(T: np.ndarray) -> np.ndarray:
    R = T[:2, :2]
    t = T[:2, 2]
    Ti = np.eye(3)
    Ti[:2, :2] = R.T
    Ti[:2, 2] = -R.T @ t
    return Ti

def hat_se2(xi: np.ndarray) -> np.ndarray:
    w, vx, vy = xi
    return np.array([[0.0, -w,  vx],
                     [w,   0.0, vy],
                     [0.0, 0.0, 0.0]])

def Exp_SE2(xi: np.ndarray) -> np.ndarray:
    w, vx, vy = xi
    v = np.array([vx, vy])
    T = np.eye(3)
    R = rot2(w)
    T[:2, :2] = R

    if abs(w) < 1e-12:
        V = np.eye(2) + 0.5 * np.array([[0.0, -w],
                                        [w,   0.0]])
    else:
        A = np.sin(w) / w
        B = (1.0 - np.cos(w)) / w
        V = np.array([[A, -B],
                      [B,  A]])
    T[:2, 2] = V @ v
    return T

def Log_SE2(T: np.ndarray) -> np.ndarray:
    R = T[:2, :2]
    t = T[:2, 2]
    w = np.arctan2(R[1, 0], R[0, 0])

    if abs(w) < 1e-12:
        Vinv = np.eye(2) - 0.5 * np.array([[0.0, -w],
                                           [w,   0.0]])
    else:
        A = np.sin(w) / w
        B = (1.0 - np.cos(w)) / w
        denom = A*A + B*B
        Vinv = (1.0/denom) * np.array([[ A,  B],
                                       [-B,  A]])
    v = Vinv @ t
    return np.array([w, v[0], v[1]])

def Ad_SE2(T: np.ndarray) -> np.ndarray:
    R = T[:2, :2]
    p = T[:2, 2]
    Ad = np.zeros((3, 3))
    Ad[0, 0] = 1.0
    Ad[1, 0] = p[1]
    Ad[2, 0] = -p[0]
    Ad[1:3, 1:3] = R
    return Ad


# ===========================
# Right Jacobian (numeric)
# ===========================

def Jr_numeric(xi: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    T0 = Exp_SE2(xi)
    T0inv = inv_se2(T0)
    Jr = np.zeros((3, 3))
    for k in range(3):
        d = np.zeros(3)
        d[k] = eps
        Tk = Exp_SE2(xi + d)
        Delta = T0inv @ Tk
        Jr[:, k] = Log_SE2(Delta) / eps
    return Jr

def Jr_inv_numeric(xi: np.ndarray) -> np.ndarray:
    return np.linalg.inv(Jr_numeric(xi))


# ===========================
# Problem instance
# ===========================

def build_instance():
    nodes = (1, 2, 3, 4, 5)
    E = [(1, 2), (2, 1), (3, 4), (4, 5), (5, 4), (5, 3)]  # directed sparse set

    T_true = {
        1: T_from_params(theta=0.55,  tx=-0.6, ty=0.2),
        2: T_from_params(theta=1.05,  tx= 0.9, ty=0.1),
        3: T_from_params(theta=-0.75, tx=-0.2, ty=1.2),
        4: T_from_params(theta=0.30,  tx= 1.1, ty=1.6),
        5: T_from_params(theta=-0.15, tx= 2.0, ty=0.9),
    }

    # Consistent with residual r_ij = Log( H_ij T_j T_i^{-1} ), noise-free measurement is T_i T_j^{-1}
    Trel_true = {(i, j): (T_true[i] @ inv_se2(T_true[j])) for (i, j) in E}

    Sigma = {
        (1, 2): np.diag([0.0060, 0.0010, 0.0080]),
        (2, 1): np.diag([0.0020, 0.0090, 0.0010]),
        (3, 4): np.diag([0.0050, 0.0070, 0.0090]),
        (4, 5): np.diag([0.0070, 0.0060, 0.0100]),
        (5, 4): np.diag([0.0090, 0.0080, 0.0060]),
        (5, 3): np.diag([0.0065, 0.0055, 0.0075]),
    }
    Omega = {e: np.linalg.inv(Sigma[e]) for e in E}

    # Connected components in undirected sense
    components = [tuple([1, 2]), tuple([3, 4, 5])]

    return nodes, E, components, T_true, Trel_true, Sigma, Omega


# ===========================
# Measurement model and residuals
# ===========================

def generate_measurements(rng, E, Trel_true, Sigma, m: int):
    H_list, xi_list = {}, {}
    for (i, j) in E:
        Hijs, xis = [], []
        for _ in range(m):
            xi = rng.multivariate_normal(mean=np.zeros(3), cov=Sigma[(i, j)])
            Hij = expm(hat_se2(xi)) @ Trel_true[(i, j)]
            Hijs.append(Hij)
            xis.append(xi)
        H_list[(i, j)] = Hijs
        xi_list[(i, j)] = xis
    return H_list, xi_list

def residual_ij(Hij: np.ndarray, Ti: np.ndarray, Tj: np.ndarray) -> np.ndarray:
    return Log_SE2(Hij @ Tj @ inv_se2(Ti))

def se2_delta(T_true: np.ndarray, T_est: np.ndarray) -> np.ndarray:
    return Log_SE2(T_true @ inv_se2(T_est))

def sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)

def stable_pinv(A: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    return np.linalg.pinv(A, rcond=rcond)


# ===========================
# Plot helpers (poses)
# ===========================

def draw_pose(ax, T, label=None, arrow_len=0.35, marker='o'):
    p = T[:2, 2]
    R = T[:2, :2]
    d = (R @ np.array([1.0, 0.0])) * arrow_len
    ax.plot(p[0], p[1], marker=marker)
    ax.quiver(p[0], p[1], d[0], d[1], angles='xy', scale_units='xy', scale=1)
    if label is not None:
        ax.text(p[0] + 0.03, p[1] + 0.03, label)

def setup_pose_axes(ax, title):
    ax.set_title(title)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

def autoset_equal_limits(ax, points_xy: np.ndarray, pad_frac: float = 0.25, min_pad: float = 0.6):
    x = points_xy[:, 0]
    y = points_xy[:, 1]
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    span = max(xmax - xmin, ymax - ymin, 1e-9)
    pad = max(min_pad, pad_frac * span)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    half = 0.5 * span + pad
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)


# ===========================
# MLE solvers
# ===========================

def solve_mle_anchor_T1_T3(H_list, E, Omega, T_true, x0=None, maxiter=900):
    if x0 is None:
        x0 = np.zeros(9)

    def unpack_x(x):
        T2x = T_from_params(x[0], x[1], x[2])
        T4x = T_from_params(x[3], x[4], x[5])
        T5x = T_from_params(x[6], x[7], x[8])
        return T2x, T4x, T5x

    cost_hist = []

    def objective(x):
        T2x, T4x, T5x = unpack_x(x)
        T = {1: T_true[1], 2: T2x, 3: T_true[3], 4: T4x, 5: T5x}
        total = 0.0
        for (i, j) in E:
            for Hij in H_list[(i, j)]:
                r = residual_ij(Hij, T[i], T[j])
                total += 0.5 * (r.T @ Omega[(i, j)] @ r)
        cost_hist.append(total)
        return total

    res = minimize(
        objective, x0, method="L-BFGS-B",
        options=dict(maxiter=maxiter, ftol=1e-11, gtol=1e-9, maxfun=9000)
    )

    T2_mle, T4_mle, T5_mle = unpack_x(res.x)
    Tmle = {1: T_true[1], 2: T2_mle, 3: T_true[3], 4: T4_mle, 5: T5_mle}
    return Tmle, res, np.array(cost_hist)

def solve_mle_full_15(H_list, nodes, E, Omega, x0=None, maxiter=1100):
    if x0 is None:
        x0 = np.zeros(15)
    node_to_idx = {n: k for k, n in enumerate(nodes)}

    def unpack(x):
        T = {}
        for n in nodes:
            k = node_to_idx[n]
            th, tx, ty = x[3*k:3*k+3]
            T[n] = T_from_params(th, tx, ty)
        return T

    def objective(x):
        T = unpack(x)
        total = 0.0
        for (i, j) in E:
            for Hij in H_list[(i, j)]:
                r = residual_ij(Hij, T[i], T[j])
                total += 0.5 * (r.T @ Omega[(i, j)] @ r)
        return total

    res = minimize(
        objective, x0, method="L-BFGS-B",
        options=dict(maxiter=maxiter, ftol=1e-11, gtol=1e-8, maxfun=12000)
    )
    return unpack(res.x), res


# ===========================
# Gauge alignment for disconnected components (quotient case)
# ===========================

def align_right_gauge_components(T_est: dict, T_true: dict, components, maxiter=300):
    c = len(components)

    node_to_comp = {}
    for k, comp in enumerate(components):
        for node in comp:
            node_to_comp[node] = k

    def objective(rvec_all):
        total = 0.0
        G = []
        for k in range(c):
            gk = rvec_all[3*k:3*k+3]
            G.append(Exp_SE2(gk))
        for node, Tn_est in T_est.items():
            k = node_to_comp[node]
            Tn_al = Tn_est @ G[k]
            e = Log_SE2(T_true[node] @ inv_se2(Tn_al))
            total += 0.5 * (e @ e)
        return total

    res = minimize(
        objective, np.zeros(3*c), method="L-BFGS-B",
        options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-9, maxfun=8000)
    )

    Gopt = []
    for k in range(c):
        gk = res.x[3*k:3*k+3]
        Gopt.append(Exp_SE2(gk))

    Tal = {node: (T_est[node] @ Gopt[node_to_comp[node]]) for node in T_est.keys()}
    return Tal, res


# ===========================
# Fisher at truth
# ===========================

def fisher_full_at_truth(nodes, E, Omega, T_true, Trel_true):
    node_to_idx = {n: k for k, n in enumerate(nodes)}
    dim = 3 * len(nodes)

    def blk(n):
        k = node_to_idx[n]
        return slice(3*k, 3*k+3)

    F = np.zeros((dim, dim))

    for (i, j) in E:
        Ti = T_true[i]
        Tj = T_true[j]
        Hij = Trel_true[(i, j)]  # noise-free measurement

        r = residual_ij(Hij, Ti, Tj)    # should be ~ 0
        Jr_inv = Jr_inv_numeric(r)      # explicit J_r^{-1}(r)
        A = Jr_inv @ Ad_SE2(Ti)

        J = np.zeros((3, dim))
        J[:, blk(i)] = -A
        J[:, blk(j)] = +A

        F += J.T @ Omega[(i, j)] @ J

    return F


# ===========================
# Printing helpers
# ===========================

def fmt_mat(M: np.ndarray) -> str:
    return np.array2string(M, precision=PRINT_PREC, suppress_small=False)

def print_header(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

def edge_str(i, j) -> str:
    return f"{i}->{j}"


# ===========================
# Main
# ===========================

def main():
    np.set_printoptions(precision=PRINT_PREC, suppress=True)
    rng = np.random.default_rng(RNG_SEED)

    nodes, E, components, T_true, Trel_true, Sigma, Omega = build_instance()

    # ---------
    # Print: T_true and T_ij_true
    # ---------
    print_header("True poses (T_true)")
    for k in nodes:
        print(f"T_{k}^true =\n{fmt_mat(T_true[k])}\n")

    print_header("True relative transforms (T_ij_true)")
    for (i, j) in E:
        print(f"T_{edge_str(i,j)}^true =\n{fmt_mat(Trel_true[(i, j)])}\n")

    # ---------
    # 1) Plot: true poses
    # ---------
    fig = plt.figure()
    ax = fig.add_subplot(111)
    for k in nodes:
        draw_pose(ax, T_true[k], label=str(k), marker='o')
    setup_pose_axes(ax, "True poses")
    pts = np.array([T_true[k][:2, 2] for k in nodes])
    autoset_equal_limits(ax, pts)
    plt.show()

    # ---------
    # 2-3) One noisy measurement per edge + print noise and H_ij
    # ---------
    H_demo, xi_demo = generate_measurements(rng, E, Trel_true, Sigma, m=M_DEMO)

    print_header("Injected noise per arc (xi_ij)")
    for (i, j) in E:
        xi = xi_demo[(i, j)][0]
        print(f"xi_{edge_str(i,j)} = {xi}")

    print_header("Noisy measurements per arc (H_ij)")
    for (i, j) in E:
        Hij = H_demo[(i, j)][0]
        print(f"H_{edge_str(i,j)} =\n{fmt_mat(Hij)}\n")

    # Plot: injected noise
    xi_first = np.vstack([xi_demo[e][0] for e in E])
    labels = [edge_str(i, j) for (i, j) in E]
    x = np.arange(len(E))

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(x, xi_first[:, 0], marker='o', label="Δθ")
    ax.plot(x, xi_first[:, 1], marker='o', label="Δx")
    ax.plot(x, xi_first[:, 2], marker='o', label="Δy")
    ax.set_title("Injected noise per arc")
    ax.set_xlabel("Arcs")
    ax.set_ylabel("Noise value")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True)
    ax.legend()
    plt.show()

    # ---------
    # 4) Anchored MLE: print T_MLE and show cost + poses
    # ---------
    Tmle_demo, res_demo, cost_hist = solve_mle_anchor_T1_T3(
        H_demo, E, Omega, T_true, x0=np.zeros(9), maxiter=1100
    )

    print_header("Anchored MLE result (T_MLE)")
    print(f"Optimization success: {res_demo.success} | message: {res_demo.message}\n")
    for k in nodes:
        print(f"T_{k}^MLE =\n{fmt_mat(Tmle_demo[k])}\n")

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(cost_hist)
    ax.set_title("Optimization cost")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost")
    ax.grid(True)
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111)
    for k in nodes:
        draw_pose(ax, Tmle_demo[k], label=str(k), marker='x')
    setup_pose_axes(ax, "Estimated poses (anchored MLE)")
    pts_mle = np.array([Tmle_demo[k][:2, 2] for k in nodes])
    autoset_equal_limits(ax, pts_mle)
    plt.show()

    # ---------
    # 5-6) Demo: T_ij_MLE, errors per arc + components (print + plots)
    # ---------
    Trel_mle_demo = {(i, j): (Tmle_demo[i] @ inv_se2(Tmle_demo[j])) for (i, j) in E}
    delta_demo = {(i, j): Log_SE2(Trel_true[(i, j)] @ inv_se2(Trel_mle_demo[(i, j)])) for (i, j) in E}

    print_header("Relative transforms from MLE (T_ij_MLE)")
    for (i, j) in E:
        print(f"T_{edge_str(i,j)}^MLE =\n{fmt_mat(Trel_mle_demo[(i, j)])}\n")

    print_header("Relative errors per arc")
    for (i, j) in E:
        d = delta_demo[(i, j)]
        print(f"delta_{edge_str(i,j)} = [Δθ, Δx, Δy] = {d} | norm = {np.linalg.norm(d):.6e}")

    norm_demo = np.array([np.linalg.norm(delta_demo[e]) for e in E])

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.bar(x, norm_demo)
    ax.set_title("Relative error norm per arc")
    ax.set_xlabel("Arcs")
    ax.set_ylabel("||log error||")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y")
    plt.show()

    Dmat = np.vstack([delta_demo[e] for e in E])
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(x, Dmat[:, 0], marker='o', label="Δθ")
    ax.plot(x, Dmat[:, 1], marker='o', label="Δx")
    ax.plot(x, Dmat[:, 2], marker='o', label="Δy")
    ax.set_title("Relative error components")
    ax.set_xlabel("Arcs")
    ax.set_ylabel("Component value")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True)
    ax.legend()
    plt.show()

    # ---------
    # 7) Fisher at truth: print matrix + eigenvalues, count zeros; then plot heatmap and spectrum
    # ---------
    F_true = fisher_full_at_truth(nodes, E, Omega, T_true, Trel_true)
    eigF = np.linalg.eigvalsh(sym(F_true))

    print_header("Fisher information matrix at truth (F(Theta_true))")
    print(fmt_mat(F_true))

    print_header("Fisher eigenvalues (sorted)")
    for k, val in enumerate(eigF, start=1):
        print(f"lambda_{k:02d} = {val:.12e}")
    n_zeros = int(np.sum(np.abs(eigF) < ZERO_EIG_TOL))
    print(f"\nZero eigenvalues (|lambda| < {ZERO_EIG_TOL:g}): {n_zeros} (expected: 6)")

    fig = plt.figure()
    ax = fig.add_subplot(111)
    im = ax.imshow(F_true, aspect='auto')
    ax.set_title("Fisher information matrix")
    ax.set_xlabel("Index")
    ax.set_ylabel("Index")
    plt.colorbar(im, ax=ax)
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.stem(np.arange(1, 3*len(nodes) + 1), eigF)
    ax.set_title("Fisher eigenvalues")
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel("Eigenvalue")
    ax.grid(True)
    plt.show()

    # ---------
    # 8-9) Monte Carlo: anchored CRB validation using Fisher at truth
    # ---------
    free_nodes = [2, 4, 5]
    node_to_idx = {n: k for k, n in enumerate(nodes)}

    def blk_full(n_):
        k_ = node_to_idx[n_]
        return slice(3*k_, 3*k_ + 3)

    idx_free = []
    for nn in free_nodes:
        s = blk_full(nn)
        idx_free.extend(range(s.start, s.stop))
    idx_free = np.array(idx_free, dtype=int)

    F_free_1 = F_true[np.ix_(idx_free, idx_free)]

    trace_cov_A = []
    trace_crb_A = []
    eigs_diff_A = []
    min_eig_A = []
    norm_diff_A = []
    x0_warm = np.zeros(9)

    print_header("Anchored Monte Carlo summary")
    for m in M_VALUES:
        errs = []
        ok = 0
        for _ in range(N_MC):
            H_list, _ = generate_measurements(rng, E, Trel_true, Sigma, m)
            Tmle, res, _ = solve_mle_anchor_T1_T3(H_list, E, Omega, T_true, x0=x0_warm, maxiter=700)
            if not res.success:
                Tmle, res, _ = solve_mle_anchor_T1_T3(H_list, E, Omega, T_true, x0=np.zeros(9), maxiter=950)
                if not res.success:
                    continue
            x0_warm = res.x.copy()

            e = np.hstack([se2_delta(T_true[nn], Tmle[nn]) for nn in free_nodes])
            errs.append(e)
            ok += 1

        errs = np.array(errs)
        if errs.shape[0] < 10:
            trace_cov_A.append(np.nan)
            trace_crb_A.append(np.nan)
            eigs_diff_A.append(np.full(9, np.nan))
            min_eig_A.append(np.nan)
            norm_diff_A.append(np.nan)
            print(f"m={m:3d} | successful trials={ok:3d} | insufficient samples")
            continue

        mu = np.mean(errs, axis=0)
        Xc = errs - mu
        Cov_emp = (Xc.T @ Xc) / (errs.shape[0] - 1)

        CRB = stable_pinv(m * F_free_1, rcond=1e-12)

        Dm = sym(Cov_emp - CRB)
        eigs = np.linalg.eigvalsh(Dm)

        tr_cov = float(np.trace(Cov_emp))
        tr_crb = float(np.trace(CRB))
        ndiff = float(np.linalg.norm(Dm, ord='fro'))

        trace_cov_A.append(tr_cov)
        trace_crb_A.append(tr_crb)
        eigs_diff_A.append(eigs)
        min_eig_A.append(float(np.min(eigs)))
        norm_diff_A.append(ndiff)

        eigs_str = ", ".join([f"{v:+.3e}" for v in eigs])
        print(f"m={m:3d} | successful trials={ok:3d} | trace(Cov)={tr_cov:.3e} | trace(CRB)={tr_crb:.3e} | min eig={min_eig_A[-1]:+.3e}")
        print(f"  eigenvalues(Sym(Cov-CRB)) = [{eigs_str}]")

    m_arr = np.array(M_VALUES, dtype=float)
    eigs_diff_A = np.vstack(eigs_diff_A)

    # --- REMOVED: Anchored trace comparison plot ---

    # Anchored eigenvalue difference plot
    fig = plt.figure()
    ax = fig.add_subplot(111)
    for k in range(9):
        ax.plot(m_arr, eigs_diff_A[:, k], marker='o', label=rf"$\lambda_{k+1}$")
    ax.axhline(0.0, linewidth=1.0)
    ax.set_xscale("log")
    ax.set_title("Anchored: eigenvalues of Sym(Cov - CRB)")
    ax.set_xlabel("m (log scale)")
    ax.set_ylabel("Eigenvalue")
    ax.grid(True, which="both")
    ax.legend(ncols=3, fontsize=8)
    plt.show()

    # ---------
    # 10-11) Monte Carlo: quotient validation
    # ---------
    evals_F, evecs_F = np.linalg.eigh(sym(F_true))
    U9 = evecs_F[:, -9:]

    trace_cov_Q = []
    trace_crb_Q = []
    eigs_diff_Q = []
    min_eig_Q = []
    norm_diff_Q = []
    x0_warm_full = np.zeros(15)

    print_header("Quotient Monte Carlo summary")
    for m in M_VALUES:
        errs_full = []
        ok = 0
        for _ in range(N_MC):
            H_list, _ = generate_measurements(rng, E, Trel_true, Sigma, m)

            Tmle, res = solve_mle_full_15(H_list, nodes, E, Omega, x0=x0_warm_full, maxiter=900)
            if not res.success:
                Tmle, res = solve_mle_full_15(H_list, nodes, E, Omega, x0=np.zeros(15), maxiter=1200)
                if not res.success:
                    continue
            x0_warm_full = res.x.copy()

            Tal, res_align = align_right_gauge_components(Tmle, T_true, components, maxiter=260)
            if not res_align.success:
                continue

            e_stack = np.hstack([se2_delta(T_true[nn], Tal[nn]) for nn in nodes])
            errs_full.append(e_stack)
            ok += 1

        errs_full = np.array(errs_full)
        if errs_full.shape[0] < 10:
            trace_cov_Q.append(np.nan)
            trace_crb_Q.append(np.nan)
            eigs_diff_Q.append(np.full(9, np.nan))
            min_eig_Q.append(np.nan)
            norm_diff_Q.append(np.nan)
            print(f"m={m:3d} | successful trials={ok:3d} | insufficient samples")
            continue

        mu = np.mean(errs_full, axis=0)
        Xc = errs_full - mu
        Cov_full = sym((Xc.T @ Xc) / (errs_full.shape[0] - 1))

        CRB_full = sym(stable_pinv(m * F_true, rcond=1e-12))

        Cov_9 = sym(U9.T @ Cov_full @ U9)
        CRB_9 = sym(U9.T @ CRB_full @ U9)

        Dm = sym(Cov_9 - CRB_9)
        eigs = np.linalg.eigvalsh(Dm)

        tr_cov = float(np.trace(Cov_9))
        tr_crb = float(np.trace(CRB_9))
        ndiff = float(np.linalg.norm(Dm, ord='fro'))

        trace_cov_Q.append(tr_cov)
        trace_crb_Q.append(tr_crb)
        eigs_diff_Q.append(eigs)
        min_eig_Q.append(float(np.min(eigs)))
        norm_diff_Q.append(ndiff)

        eigs_str = ", ".join([f"{v:+.3e}" for v in eigs])
        print(f"m={m:3d} | successful trials={ok:3d} | trace(Cov)={tr_cov:.3e} | trace(CRB)={tr_crb:.3e} | min eig={min_eig_Q[-1]:+.3e}")
        print(f"  eigenvalues(Sym(Cov-CRB)) = [{eigs_str}]")

    eigs_diff_Q = np.vstack(eigs_diff_Q)
    # Quotient eigenvalue difference plot
    fig = plt.figure()
    ax = fig.add_subplot(111)
    for k in range(9):
        ax.plot(m_arr, eigs_diff_Q[:, k], marker='o', label=rf"$\lambda_{k+1}$")
    ax.axhline(0.0, linewidth=1.0)
    ax.set_xscale("log")
    ax.set_title("Quotient: eigenvalues of Sym(Cov - CRB)")
    ax.set_xlabel("m (log scale)")
    ax.set_ylabel("Eigenvalue")
    ax.grid(True, which="both")
    ax.legend(ncols=3, fontsize=8)
    plt.show()

    # ---------
    # Final plots: Frobenius norm of Cov - CRB vs m (anchored and quotient)
    # ---------
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(m_arr, norm_diff_A, marker='o')
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Anchored: ||Cov - CRB|| (Frobenius norm)")
    ax.set_xlabel("m (log scale)")
    ax.set_ylabel("||Cov - CRB|| (log scale)")
    ax.grid(True, which="both")
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(m_arr, norm_diff_Q, marker='o')
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Quotient: ||Cov - CRB|| (Frobenius norm)")
    ax.set_xlabel("m (log scale)")
    ax.set_ylabel("||Cov - CRB|| (log scale)")
    ax.grid(True, which="both")
    plt.show()


if __name__ == "__main__":
    main()

     
================================================================================
True poses (T_true)
================================================================================
T_1^true =
[[ 0.852525 -0.522687 -0.6     ]
 [ 0.522687  0.852525  0.2     ]
 [ 0.        0.        1.      ]]

T_2^true =
[[ 0.497571 -0.867423  0.9     ]
 [ 0.867423  0.497571  0.1     ]
 [ 0.        0.        1.      ]]

T_3^true =
[[ 0.731689  0.681639 -0.2     ]
 [-0.681639  0.731689  1.2     ]
 [ 0.        0.        1.      ]]

T_4^true =
[[ 0.955336 -0.29552   1.1     ]
 [ 0.29552   0.955336  1.6     ]
 [ 0.        0.        1.      ]]

T_5^true =
[[ 0.988771  0.149438  2.      ]
 [-0.149438  0.988771  0.9     ]
 [ 0.        0.        1.      ]]


================================================================================
True relative transforms (T_ij_true)
================================================================================
T_1->2^true =
[[ 0.877583  0.479426 -1.437767]
 [-0.479426  0.877583  0.543725]
 [ 0.        0.        1.      ]]

T_2->1^true =
[[ 0.877583 -0.479426  1.522435]
 [ 0.479426  0.877583  0.212139]
 [ 0.        0.        1.      ]]

T_3->4^true =
[[ 0.497571  0.867423 -2.135205]
 [-0.867423  0.497571  1.358052]
 [ 0.        0.        1.      ]]

T_4->5^true =
[[ 0.900447 -0.434966 -0.309425]
 [ 0.434966  0.900447 -0.080333]
 [ 0.        0.        1.      ]]

T_5->4^true =
[[ 0.900447  0.434966  0.313563]
 [-0.434966  0.900447 -0.062253]
 [ 0.        0.        1.      ]]

T_5->3^true =
[[ 0.825336 -0.564642  2.842638]
 [ 0.564642  0.825336  0.022526]
 [ 0.        0.        1.      ]]


================================================================================
Injected noise per arc (xi_ij)
================================================================================
xi_1->2 = [ 0.023141 -0.008669  0.00011 ]
xi_2->1 = [-0.020333 -0.084489 -0.031359]
xi_3->4 = [-0.034804  0.11213   0.005706]
xi_4->5 = [ 0.040983  0.027644 -0.062047]
xi_5->4 = [ 0.01     -0.083224 -0.002266]
xi_5->3 = [-0.108374 -0.033938  0.060215]

================================================================================
Noisy measurements per arc (H_ij)
================================================================================
H_1->2 =
[[ 0.888441  0.458991 -1.458632]
 [-0.458991  0.888441  0.510321]
 [ 0.        0.        1.      ]]

H_2->1 =
[[ 0.887149 -0.461483  1.441631]
 [ 0.461483  0.887149  0.150643]
 [ 0.        0.        1.      ]]

H_3->4 =
[[ 0.467086  0.884212 -1.974449]
 [-0.884212  0.467086  1.435282]
 [ 0.        0.        1.      ]]

H_4->5 =
[[ 0.88187  -0.471493 -0.276966]
 [ 0.471493  0.88187  -0.154407]
 [ 0.        0.        1.      ]]

H_5->4 =
[[ 0.904752  0.425939  0.230959]
 [-0.425939  0.904752 -0.061796]
 [ 0.        0.        1.      ]]

H_5->3 =
[[ 0.881566 -0.47206   2.797786]
 [ 0.47206   0.881566 -0.223137]
 [ 0.        0.        1.      ]]


================================================================================
Anchored MLE result (T_MLE)
================================================================================
Optimization success: True | message: CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH

T_1^MLE =
[[ 0.852525 -0.522687 -0.6     ]
 [ 0.522687  0.852525  0.2     ]
 [ 0.        0.        1.      ]]

T_2^MLE =
[[ 0.500389 -0.8658    0.90852 ]
 [ 0.8658    0.500389  0.075166]
 [ 0.        0.        1.      ]]

T_3^MLE =
[[ 0.731689  0.681639 -0.2     ]
 [-0.681639  0.731689  1.2     ]
 [ 0.        0.        1.      ]]

T_4^MLE =
[[ 0.962274 -0.272081  1.094225]
 [ 0.272081  0.962274  1.553796]
 [ 0.        0.        1.      ]]

T_5^MLE =
[[ 0.977083  0.212857  1.989414]
 [-0.212857  0.977083  0.817888]
 [ 0.        0.        1.      ]]



================================================================================
Relative transforms from MLE (T_ij_MLE)
================================================================================
T_1->2^MLE =
[[ 0.879137  0.476569 -1.434535]
 [-0.476569  0.879137  0.566891]
 [ 0.        0.        1.      ]]

T_2->1^MLE =
[[ 0.879137 -0.476569  1.531316]
 [ 0.476569  0.879137  0.18528 ]
 [ 0.        0.        1.      ]]

T_3->4^MLE =
[[ 0.518624  0.855002 -2.09599 ]
 [-0.855002  0.518624  1.329729]
 [ 0.        0.        1.      ]]

T_4->5^MLE =
[[ 0.882308 -0.470672 -0.276094]
 [ 0.470672  0.882308 -0.104196]
 [ 0.        0.        1.      ]]

T_5->4^MLE =
[[ 0.882308  0.470672  0.292642]
 [-0.470672  0.882308 -0.038017]
 [ 0.        0.        1.      ]]

T_5->3^MLE =
[[ 0.860012 -0.510273  2.773744]
 [ 0.510273  0.860012 -0.112072]
 [ 0.        0.        1.      ]]


================================================================================
Relative errors per arc
================================================================================
delta_1->2 = [Δθ, Δx, Δy] = [-0.003252 -0.005038 -0.027837] | norm = 2.847558e-02
delta_2->1 = [Δθ, Δx, Δy] = [ 0.003252 -0.008235  0.021893] | norm = 2.361578e-02
delta_3->4 = [Δθ, Δx, Δy] = [-0.024445 -0.072064 -0.023393] | norm = 7.961168e-02
delta_4->5 = [Δθ, Δx, Δy] = [-0.040053 -0.029632  0.012133] | norm = 5.127841e-02
delta_5->4 = [Δθ, Δx, Δy] = [ 0.040053  0.018911 -0.036373] | norm = 5.731366e-02
delta_5->3 = [Δθ, Δx, Δy] = [ 0.064498  0.065982 -0.04657 ] | norm = 1.033554e-01


================================================================================
Fisher information matrix at truth (F(Theta_true))
================================================================================
[[ 1562.777778  -565.445889  -498.050086 -1562.777778   565.445889
    498.050086     0.           0.           0.           0.
      0.           0.           0.           0.           0.      ]
 [ -565.445889  1540.879905    -6.254613   565.445889 -1540.879905
      6.254613     0.           0.           0.           0.
      0.           0.           0.           0.           0.      ]
 [ -498.050086    -6.254613   695.231206   498.050086     6.254613
   -695.231206     0.           0.           0.           0.
      0.           0.           0.           0.           0.      ]
 [-1562.777778   565.445889   498.050086  1562.777778  -565.445889
   -498.050086     0.           0.           0.           0.
      0.           0.           0.           0.           0.      ]
 [  565.445889 -1540.879905     6.254613  -565.445889  1540.879905
     -6.254613     0.           0.           0.           0.
      0.           0.           0.           0.           0.      ]
 [  498.050086     6.254613  -695.231206  -498.050086    -6.254613
    695.231206     0.           0.           0.           0.
      0.           0.           0.           0.           0.      ]
 [    0.           0.           0.           0.           0.
      0.        1244.610945   311.933922  -106.106663  -410.15873
   -110.28485   -133.112112  -834.452214  -201.649072   239.218775]
 [    0.           0.           0.           0.           0.
      0.         311.933922   308.84237     22.99738   -110.28485
   -128.10694    -15.833254  -201.649072  -180.73543     -7.164126]
 [    0.           0.           0.           0.           0.
      0.        -106.106663    22.99738    260.277399  -133.112112
    -15.833254  -125.861314   239.218775    -7.164126  -134.416085]
 [    0.           0.           0.           0.           0.
      0.        -410.15873   -110.28485   -133.112112  1979.710317
    493.583481  -363.55886  -1569.551587  -383.298631   496.670972]
 [    0.           0.           0.           0.           0.
      0.        -110.28485   -128.10694    -15.833254   493.583481
    414.88195     -9.144833  -383.298631  -286.77501     24.978087]
 [    0.           0.           0.           0.           0.
      0.        -133.112112   -15.833254  -125.861314  -363.55886
     -9.144833   397.419637   496.670972    24.978087  -271.558323]
 [    0.           0.           0.           0.           0.
      0.        -834.452214  -201.649072   239.218775 -1569.551587
   -383.298631   496.670972  2404.003802   584.947704  -735.889747]
 [    0.           0.           0.           0.           0.
      0.        -201.649072  -180.73543     -7.164126  -383.298631
   -286.77501     24.978087   584.947704   467.51044    -17.813961]
 [    0.           0.           0.           0.           0.
      0.         239.218775    -7.164126  -134.416085   496.670972
     24.978087  -271.558323  -735.889747   -17.813961   405.974408]]

================================================================================
Fisher eigenvalues (sorted)
================================================================================
lambda_01 = -1.174378273699e-12
lambda_02 = -4.562853183251e-13
lambda_03 = -1.250556933297e-13
lambda_04 = -1.176529695110e-14
lambda_05 = 7.212820680056e-14
lambda_06 = 1.132990195146e-13
lambda_07 = 9.694896548022e+01
lambda_08 = 3.107344975754e+02
lambda_09 = 4.360876355214e+02
lambda_10 = 6.693529374593e+02
lambda_11 = 8.150612095140e+02
lambda_12 = 1.949741713716e+03
lambda_13 = 2.372693355627e+03
lambda_14 = 4.410023212637e+03
lambda_15 = 4.420365518979e+03

Zero eigenvalues (|lambda| < 1e-09): 6 (expected: 6)


================================================================================
Anchored Monte Carlo summary
================================================================================
m=  1 | successful trials= 60 | trace(Cov)=2.987e-02 | trace(CRB)=3.845e-02 | min eig=-1.280e-02
  eigenvalues(Sym(Cov-CRB)) = [-1.280e-02, -3.969e-03, -1.942e-03, -5.168e-04, -3.419e-05, +5.480e-04, +7.447e-04, +1.512e-03, +7.885e-03]
m=  2 | successful trials= 60 | trace(Cov)=1.872e-02 | trace(CRB)=1.922e-02 | min eig=-6.797e-03
  eigenvalues(Sym(Cov-CRB)) = [-6.797e-03, -2.189e-03, -8.579e-04, -4.642e-04, +1.102e-04, +1.486e-04, +8.651e-04, +1.701e-03, +6.981e-03]
m=  5 | successful trials= 60 | trace(Cov)=5.694e-03 | trace(CRB)=7.689e-03 | min eig=-2.704e-03
  eigenvalues(Sym(Cov-CRB)) = [-2.704e-03, -8.777e-04, -3.715e-04, -1.263e-04, -1.625e-05, +1.711e-04, +2.327e-04, +4.116e-04, +1.285e-03]
m= 10 | successful trials= 60 | trace(Cov)=3.217e-03 | trace(CRB)=3.845e-03 | min eig=-1.410e-03
  eigenvalues(Sym(Cov-CRB)) = [-1.410e-03, -3.191e-04, -1.932e-04, -4.106e-05, +1.911e-05, +8.974e-05, +1.391e-04, +1.775e-04, +9.105e-04]
m= 20 | successful trials= 60 | trace(Cov)=1.567e-03 | trace(CRB)=1.922e-03 | min eig=-6.736e-04
  eigenvalues(Sym(Cov-CRB)) = [-6.736e-04, -1.994e-04, -9.595e-05, -1.184e-05, +3.601e-06, +2.764e-05, +4.901e-05, +1.123e-04, +4.328e-04]
m= 50 | successful trials= 60 | trace(Cov)=5.748e-04 | trace(CRB)=7.689e-04 | min eig=-2.858e-04
  eigenvalues(Sym(Cov-CRB)) = [-2.858e-04, -7.082e-05, -3.836e-05, -7.194e-06, +1.482e-06, +1.466e-05, +2.275e-05, +5.852e-05, +1.106e-04]
m=100 | successful trials= 60 | trace(Cov)=3.194e-04 | trace(CRB)=3.845e-04 | min eig=-1.405e-04
  eigenvalues(Sym(Cov-CRB)) = [-1.405e-04, -3.375e-05, -1.994e-05, -2.402e-06, +3.387e-06, +5.512e-06, +1.117e-05, +1.671e-05, +9.469e-05]
m=150 | successful trials= 60 | trace(Cov)=1.785e-04 | trace(CRB)=2.563e-04 | min eig=-9.646e-05
  eigenvalues(Sym(Cov-CRB)) = [-9.646e-05, -2.810e-05, -1.298e-05, -1.808e-06, -5.533e-07, +2.372e-06, +4.218e-06, +1.775e-05, +3.772e-05]

================================================================================
Quotient Monte Carlo summary
================================================================================
m=  1 | successful trials= 60 | trace(Cov)=8.396e-03 | trace(CRB)=1.993e-02 | min eig=-8.824e-03
  eigenvalues(Sym(Cov-CRB)) = [-8.824e-03, -2.136e-03, -1.898e-03, -8.764e-04, -2.397e-04, +1.493e-05, +2.492e-04, +7.617e-04, +1.411e-03]
m=  2 | successful trials= 60 | trace(Cov)=4.946e-03 | trace(CRB)=9.967e-03 | min eig=-4.359e-03
  eigenvalues(Sym(Cov-CRB)) = [-4.359e-03, -9.643e-04, -8.105e-04, -4.120e-04, -5.348e-05, -1.616e-05, +2.065e-04, +4.331e-04, +9.552e-04]
m=  5 | successful trials= 60 | trace(Cov)=1.544e-03 | trace(CRB)=3.987e-03 | min eig=-1.880e-03
  eigenvalues(Sym(Cov-CRB)) = [-1.880e-03, -4.000e-04, -3.290e-04, -1.942e-04, -7.437e-05, -1.076e-05, +5.008e-05, +1.265e-04, +2.683e-04]
m= 10 | successful trials= 60 | trace(Cov)=8.262e-04 | trace(CRB)=1.993e-03 | min eig=-9.378e-04
  eigenvalues(Sym(Cov-CRB)) = [-9.378e-04, -1.941e-04, -1.572e-04, -8.902e-05, -5.725e-06, +1.979e-05, +2.612e-05, +4.489e-05, +1.258e-04]
m= 20 | successful trials= 60 | trace(Cov)=4.413e-04 | trace(CRB)=9.967e-04 | min eig=-4.165e-04
  eigenvalues(Sym(Cov-CRB)) = [-4.165e-04, -9.603e-05, -8.417e-05, -4.780e-05, -1.702e-05, -9.840e-06, +2.216e-05, +2.735e-05, +6.648e-05]
m= 50 | successful trials= 60 | trace(Cov)=1.727e-04 | trace(CRB)=3.987e-04 | min eig=-1.779e-04
  eigenvalues(Sym(Cov-CRB)) = [-1.779e-04, -3.787e-05, -3.100e-05, -1.822e-05, -1.116e-05, -4.344e-07, +1.125e-05, +1.417e-05, +2.513e-05]
m=100 | successful trials= 60 | trace(Cov)=9.127e-05 | trace(CRB)=1.993e-04 | min eig=-8.605e-05
  eigenvalues(Sym(Cov-CRB)) = [-8.605e-05, -1.782e-05, -1.668e-05, -9.369e-06, -2.089e-06, -1.132e-06, +4.288e-06, +6.076e-06, +1.470e-05]
m=150 | successful trials= 60 | trace(Cov)=5.409e-05 | trace(CRB)=1.329e-04 | min eig=-5.668e-05
  eigenvalues(Sym(Cov-CRB)) = [-5.668e-05, -1.386e-05, -1.220e-05, -5.931e-06, -3.612e-06, -2.321e-07, +1.490e-06, +2.582e-06, +9.637e-06]


