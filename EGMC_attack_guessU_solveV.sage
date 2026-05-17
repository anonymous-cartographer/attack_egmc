from dataclasses import dataclass
from itertools import combinations, islice
from tqdm import tqdm
from sage.all import *
import os
import random as _random
import time

_SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
if not os.path.exists(os.path.join(_SCRIPT_DIR, "EGMC_generator.sage")):
    _SCRIPT_DIR = os.getcwd()
load(os.path.join(_SCRIPT_DIR, "EGMC_generator.sage"))


# =============================================================
# Utilities
# =============================================================

def pad_to_length(lst, length, zero):
    if len(lst) >= length:
        return lst[:length]
    return lst + [zero] * (length - len(lst))


def rowspace_basis_mats(F, mats):
    if not mats:
        return []
    nr, nc = mats[0].nrows(), mats[0].ncols()
    rows = [vector(F, X.list()) for X in mats]
    return [Matrix(F, nr, nc, list(v))
            for v in Matrix(F, rows).row_space().basis()]


def membership_precompute(F, basis_mats):
    B = Matrix(F, [vector(F, X.list()) for X in basis_mats])
    return B, B.rank()


def is_in_span(B, rankB, v_flat):
    return Matrix(B.rows() + [v_flat]).rank() == rankB


def span_dim_matrix_code(F, mats):
    if not mats:
        return 0
    return Matrix(F, [vector(F, X.list()) for X in mats]).rank()


def _assemble_matrix_from_alpha(K_mats_E, alpha):
    E = K_mats_E[0].base_ring()
    W = zero_matrix(E, K_mats_E[0].nrows(), K_mats_E[0].ncols())
    for t, at in enumerate(alpha):
        if at != 0:
            W += at * K_mats_E[t]
    return W


# =============================================================
# 1. Matrix-H linear system over F_q for fixed U and pivot chart J
# =============================================================

def kernel_basis_Fq_matrix_H(F, C_basis, U, m, k, N, J):
    """
    Build the matrix-H linearized system in the pivot chart H_J=I_s.

    Unknown layout is row-major as a product matrix Z in F^(R x N):
        row 0                         : y_r
        row 1 + b*k + ia              : x_{b,a,r}
    where b=0..s-1 and a runs over the complement of J.

    For each public E_i = U C_i and each b, the equation is
        sum_r E_i[J[b], r] y_r
      + sum_{a notin J} sum_r E_i[a, r] x_{b,a,r} = 0.
    """
    s = int(m - k)
    if s <= 0:
        raise ValueError("matrix-H variant requires m > k.")
    if len(J) != s:
        raise ValueError(f"pivot chart must have size s={s}.")

    J = list(J)
    comp = [a for a in range(m) if a not in J]
    if len(comp) != k:
        raise ValueError("pivot complement size does not equal k.")

    mk = len(C_basis)
    Rz = 1 + s * k
    n_unknowns = Rz * N
    A = Matrix(F, mk * s, n_unknowns)

    for i, Ci in enumerate(C_basis):
        Ei = U * Ci
        for b in range(s):
            row = i * s + b
            jb = J[b]
            for r in range(N):
                A[row, r] = Ei[jb, r]
            for ia, a in enumerate(comp):
                z_row = 1 + b * k + ia
                base = z_row * N
                for r in range(N):
                    A[row, base + r] = Ei[a, r]

    K_vecs = A.right_kernel().basis()
    K_mats = [Matrix(F, Rz, N, list(v)) for v in K_vecs]
    return A, K_mats, comp


# =============================================================
# 2. Direct degree-2 Macaulay construction over F_q
# =============================================================

def _quad_index(s, t, n):
    """Flat index of monomial a_s*a_t for s <= t."""
    return s * (2 * n - s - 1) // 2 + t


def build_macaulay_direct(F, K0, Kv, n_eq_cap):
    """
    Build the degree-2 Macaulay matrix of all 2x2 minors of
        W = K0 + sum_s a_s Kv[s]
    directly over F_q.

    Column layout:
        0                    : constant
        1 .. n_vars          : linear variables
        1+n_vars .. end      : quadratic monomials a_s a_t, s <= t
    """
    n_vars = len(Kv)
    if n_vars == 0:
        return None, 0, 1

    nrows = K0.nrows()
    ncols = K0.ncols()
    n_mons = 1 + n_vars + n_vars * (n_vars + 1) // 2
    qbase = 1 + n_vars

    minor_idx = [(a, b, c, d)
                 for a in range(nrows) for b in range(a + 1, nrows)
                 for c in range(ncols) for d in range(c + 1, ncols)]
    _random.shuffle(minor_idx)

    n_eq = min(len(minor_idx), int(n_eq_cap))
    minor_idx = minor_idx[:n_eq]

    K0_ac = [K0[mn[0], mn[2]] for mn in minor_idx]
    K0_bd = [K0[mn[1], mn[3]] for mn in minor_idx]
    K0_ad = [K0[mn[0], mn[3]] for mn in minor_idx]
    K0_bc = [K0[mn[1], mn[2]] for mn in minor_idx]

    Kv_ac = [[Kv[s][mn[0], mn[2]] for mn in minor_idx]
             for s in range(n_vars)]
    Kv_bd = [[Kv[s][mn[1], mn[3]] for mn in minor_idx]
             for s in range(n_vars)]
    Kv_ad = [[Kv[s][mn[0], mn[3]] for mn in minor_idx]
             for s in range(n_vars)]
    Kv_bc = [[Kv[s][mn[1], mn[2]] for mn in minor_idx]
             for s in range(n_vars)]

    mac_data = [F(0)] * (n_eq * n_mons)

    for i in range(n_eq):
        off = i * n_mons
        mac_data[off] = K0_ac[i] * K0_bd[i] - K0_ad[i] * K0_bc[i]

        for s in range(n_vars):
            mac_data[off + 1 + s] = (
                Kv_ac[s][i] * K0_bd[i] + K0_ac[i] * Kv_bd[s][i]
              - Kv_ad[s][i] * K0_bc[i] - K0_ad[i] * Kv_bc[s][i])

        for s in range(n_vars):
            qi = _quad_index(s, s, n_vars)
            mac_data[off + qbase + qi] = (
                Kv_ac[s][i] * Kv_bd[s][i] - Kv_ad[s][i] * Kv_bc[s][i])

        for s in range(n_vars):
            sac = Kv_ac[s][i]; sbd = Kv_bd[s][i]
            sad = Kv_ad[s][i]; sbc = Kv_bc[s][i]
            for t in range(s + 1, n_vars):
                qi = _quad_index(s, t, n_vars)
                mac_data[off + qbase + qi] = (
                    sac * Kv_bd[t][i] + Kv_ac[t][i] * sbd
                  - sad * Kv_bc[t][i] - Kv_ad[t][i] * sbc)

    Mac = Matrix(F, n_eq, n_mons, mac_data)
    nonzero = [i for i in range(n_eq) if Mac.row(i) != 0]
    if not nonzero:
        return None, n_vars, n_mons
    return Mac.matrix_from_rows(nonzero), n_vars, n_mons


# =============================================================
# 3. FGLM eigenvalue solver over F_q
# =============================================================

def fglm_solve_from_macaulay(F, E, d, Mac):
    """
    Solve a residual degree-2 system via a multiplication matrix.
    Returns a list of solutions [c_0,...,c_{d-1}] in E.
    """
    if d == 0:
        return [[]]

    n_mons = Mac.ncols()
    n_low = 1 + d

    Mac_low = Mac.matrix_from_columns(range(n_low))
    Mac_high = Mac.matrix_from_columns(range(n_low, n_mons))

    try:
        R = Mac_high.solve_right(-Mac_low)
    except ValueError:
        return None

    M = Matrix(F, n_low, n_low)
    M[1, 0] = F(1)
    for l in range(1, n_low):
        high_idx = l - 1
        for row in range(n_low):
            M[row, l] = R[high_idx, row]

    Mt = M.transpose()
    roots = Mt.charpoly('x').change_ring(E).roots()
    if not roots:
        return []

    Mt_E = Mt.change_ring(E)
    Id = identity_matrix(E, n_low)
    sols = []
    for lam, _mult in roots:
        for v in (Mt_E - lam * Id).right_kernel().basis():
            if v[0] == 0:
                continue
            vn = v / v[0]
            sols.append([E(vn[j + 1]) for j in range(d)])
    return sols


# =============================================================
# 4. XL + FGLM rank-1 solver
# =============================================================

def xl_rank1(K_mats_Fq, F, E, macaulay_cap_factor=1,
             return_stats=False, verbose=False, all_t0=True,
             max_rank1=1, accept=None):
    """
    Find rank-1 matrices in span_E(K_mats_Fq).

    Heavy linear algebra is over F_q.  The right kernel of the first
    Macaulay system is projected to degree-1 alpha coordinates before
    constructing the residual system.
    """
    r = len(K_mats_Fq)
    stats = {"r": r, "solver": "matrixH_xl_fglm_fast",
             "t0_solved": None, "linearization_nullity": None,
             "raw_linearization_nullity": None,
             "residual_vars": None}

    if r == 0:
        return (None, None, stats) if return_stats else (None, None)

    nrows = K_mats_Fq[0].nrows()
    ncols = K_mats_Fq[0].ncols()
    K_mats_E = [K.change_ring(E) for K in K_mats_Fq]
    found = []
    t0_list = list(range(r)) if all_t0 else [0]

    for t0 in t0_list:
        var_idx = [i for i in range(r) if i != t0]
        n_vars = len(var_idx)

        if n_vars == 0:
            Z_E = K_mats_E[t0]
            if Z_E != 0 and Z_E.rank() == 1:
                av = vector(E, [E(1) if i == t0 else E(0) for i in range(r)])
                if accept is None or accept(av, Z_E):
                    stats.update(t0_solved=t0, linearization_nullity=0,
                                 residual_vars=0)
                    found.append((av, Z_E))
            if found:
                break
            continue

        n_mons = 1 + n_vars + n_vars * (n_vars + 1) // 2
        K0 = K_mats_Fq[t0]
        Kv = [K_mats_Fq[s] for s in var_idx]

        Mac, _, _ = build_macaulay_direct(
            F, K0, Kv, int(macaulay_cap_factor) * n_mons)
        if Mac is None or Mac.nrows() == 0:
            continue

        rhs_col = Mac.column(0)
        LHS = Mac.matrix_from_columns(range(1, n_mons))
        try:
            x_part = LHS.solve_right(-rhs_col)
        except ValueError:
            if verbose:
                tqdm.write(f"    [XL] t0={t0}: inconsistent => skip")
            continue

        raw_ker_basis = LHS.right_kernel().basis()
        raw_nullity = len(raw_ker_basis)
        if raw_ker_basis:
            projected = [vector(F, [kb[s] for s in range(n_vars)])
                         for kb in raw_ker_basis]
            ker_basis = Matrix(F, projected).row_space().basis()
        else:
            ker_basis = []
        nullity = len(ker_basis)

        if verbose:
            tqdm.write(f"    [XL] t0={t0}: Mac {Mac.nrows()}x{Mac.ncols()} | "
                       f"raw_nullity={raw_nullity}, alpha_nullity={nullity}")

        if nullity == 0:
            alpha_E = [E(0)] * r
            alpha_E[t0] = E(1)
            for s in range(n_vars):
                alpha_E[var_idx[s]] = E(x_part[s])

            av = vector(E, alpha_E)
            Z_E = _assemble_matrix_from_alpha(K_mats_E, av)
            if Z_E != 0 and Z_E.rank() == 1:
                if accept is None or accept(av, Z_E):
                    stats.update(t0_solved=t0, linearization_nullity=0,
                                 raw_linearization_nullity=raw_nullity,
                                 residual_vars=0)
                    found.append((av, Z_E))
            if found:
                break
            continue

        stats.update(linearization_nullity=nullity,
                     raw_linearization_nullity=raw_nullity,
                     residual_vars=nullity)

        flat_len = nrows * ncols
        Kv_flat = Matrix(F, n_vars, flat_len,
                         [Kv[s].list() for s in range(n_vars)])
        p_vec = vector(F, [x_part[s] for s in range(n_vars)])
        W0_flat = vector(F, K0.list()) + p_vec * Kv_flat
        W0 = Matrix(F, nrows, ncols, list(W0_flat))

        Wj_list = []
        for j in range(nullity):
            bj = vector(F, [ker_basis[j][s] for s in range(n_vars)])
            Wj_flat = bj * Kv_flat
            Wj_list.append(Matrix(F, nrows, ncols, list(Wj_flat)))

        d = nullity
        n_mons_c = 1 + d + d * (d + 1) // 2
        Mac_c, _, _ = build_macaulay_direct(
            F, W0, Wj_list, int(macaulay_cap_factor) * n_mons_c)
        if Mac_c is None or Mac_c.nrows() == 0:
            alpha_E = [E(0)] * r
            alpha_E[t0] = E(1)
            for s in range(n_vars):
                alpha_E[var_idx[s]] = E(x_part[s])
            av = vector(E, alpha_E)
            Z_E = _assemble_matrix_from_alpha(K_mats_E, av)
            if Z_E != 0 and Z_E.rank() == 1:
                if accept is None or accept(av, Z_E):
                    stats["t0_solved"] = t0
                    found.append((av, Z_E))
            if found:
                break
            continue

        try:
            sols = fglm_solve_from_macaulay(F, E, d, Mac_c)
            if sols is None:
                if verbose:
                    tqdm.write(f"    [FGLM] t0={t0}: reduction failed")
                continue
        except Exception as exc:
            if verbose:
                tqdm.write(f"    [FGLM] t0={t0}: failed: {exc}")
            continue

        if verbose:
            tqdm.write(f"    [FGLM] t0={t0}: "
                       f"{len(sols)} eigenvalue solutions on {d} vars")

        for sol in sols:
            alpha_E = [E(0)] * r
            alpha_E[t0] = E(1)
            for s in range(n_vars):
                val = E(x_part[s])
                for j in range(d):
                    val += sol[j] * E(ker_basis[j][s])
                alpha_E[var_idx[s]] = val

            av = vector(E, alpha_E)
            Z_E = _assemble_matrix_from_alpha(K_mats_E, av)
            if Z_E == 0 or Z_E.rank() != 1:
                continue
            if accept is not None and not accept(av, Z_E):
                continue
            stats["t0_solved"] = t0
            found.append((av, Z_E))
            if len(found) >= max_rank1:
                break

        if len(found) >= max_rank1:
            break

    if max_rank1 == 1:
        if found:
            return (found[0][0], found[0][1], stats) if return_stats \
                   else (found[0][0], found[0][1])
        return (None, None, stats) if return_stats else (None, None)
    return (found, stats) if return_stats else found


# =============================================================
# Reconstruction and checks
# =============================================================

def E_to_F_row(F, x, m):
    return vector(F, pad_to_length(x.list(), m, F(0)))


def reconstruct_V(F, y_vec_E, m, N):
    V = Matrix(F, N, m)
    for r in range(N):
        V.set_row(r, E_to_F_row(F, y_vec_E[r], m))
    return V


def reconstruct_H_from_Z(E, Z_E, J, comp, m, k):
    s = int(m - k)
    pivot_col = None
    for r in range(Z_E.ncols()):
        if Z_E[0, r] != 0:
            pivot_col = r
            break
    if pivot_col is None:
        raise ValueError("rank-1 product matrix has zero y-row.")

    H = zero_matrix(E, s, m)
    for b, j in enumerate(J):
        H[b, j] = E(1)
    y0 = Z_E[0, pivot_col]
    for b in range(s):
        for ia, a in enumerate(comp):
            z_row = 1 + b * k + ia
            H[b, a] = Z_E[z_row, pivot_col] / y0
    return H


def companion_matrix_from_monic_poly(F, f):
    m = f.degree()
    coeffs = pad_to_length(f.list(), m + 1, F(0))[:m + 1]
    C = zero_matrix(F, m, m)
    for i in range(m - 1):
        C[i + 1, i] = F(1)
    for i in range(m):
        C[i, m - 1] = -F(coeffs[i])
    return C


def attack_extension_and_companion(F, m, name="a_attack_matrixH"):
    """
    Build a relative degree-m extension over F, also for non-prime F.
    """
    R = PolynomialRing(F, "X_attack_matrixH")
    f = R.irreducible_element(m, algorithm="random").monic()
    E = F.extension(f, name=name)
    Cf = companion_matrix_from_monic_poly(F, f)
    return E, Cf


def verify_Cf_stability(F, Cf, S_basis_mats):
    S_basis = rowspace_basis_mats(F, S_basis_mats)
    B, rankB = membership_precompute(F, S_basis)
    for S in S_basis:
        v = vector(F, (Cf * S).list())
        if not is_in_span(B, rankB, v):
            return False
    return True


def left_stabilizer_dimension(F, S_basis_mats):
    S_basis = rowspace_basis_mats(F, S_basis_mats)
    if not S_basis:
        return 0

    m = S_basis[0].nrows()
    n = S_basis[0].ncols()
    B = Matrix(F, [vector(F, S.list()) for S in S_basis])
    checks = B.right_kernel().basis()
    if not checks:
        return int(m * m)

    rows = []
    for S in S_basis:
        for h in checks:
            row = []
            for p in range(m):
                for q in range(m):
                    coeff = F(0)
                    for c in range(n):
                        coeff += h[p * n + c] * S[q, c]
                    row.append(coeff)
            rows.append(row)

    if not rows:
        return int(m * m)
    return int(m * m - Matrix(F, rows).rank())


# =============================================================
# Grassmannian enumeration for U
# =============================================================

def gaussian_binomial_int(q, N, r):
    q = ZZ(q)
    N = ZZ(N)
    r = ZZ(r)
    num = ZZ(1)
    den = ZZ(1)
    for i in range(int(r)):
        num *= q**N - q**i
        den *= q**r - q**i
    return int(num // den)


def iter_all_U_grassmannian_rref(F, m_ell1, m):
    cols = list(range(int(m_ell1)))
    rdim = int(m)
    for pivots in combinations(cols, rdim):
        pivots = list(pivots)
        free_cols = [j for j in cols if j not in pivots]
        var_positions = []
        for j in free_cols:
            for i in range(rdim):
                if pivots[i] < j:
                    var_positions.append((i, j))
        d = len(var_positions)
        for v in VectorSpace(F, d):
            R = zero_matrix(F, rdim, int(m_ell1))
            for i in range(rdim):
                R[i, pivots[i]] = F(1)
            for t in range(d):
                i, j = var_positions[t]
                R[i, j] = v[t]
            yield R


# =============================================================
# Config + attack driver
# =============================================================

@dataclass(frozen=True)
class MatrixHAttackConfig:
    q: int
    m: int
    k: int
    ell1: int
    ell2: int
    max_U_guesses: int = None
    max_pivot_charts: int = None
    macaulay_cap_factor: int = 1
    accept_requires_stabilizer_dim: bool = True
    accept_requires_stability: bool = False
    accept_requires_dimS_mk: bool = True


def run_attack(C_basis, cfg: MatrixHAttackConfig, verbose=True, fixed_U=None):
    F = C_basis[0].base_ring()
    mk = cfg.m * cfg.k
    m_ell1 = cfg.m + cfg.ell1
    N = cfg.m + cfg.ell2
    s = cfg.m - cfg.k

    if s <= 0:
        raise ValueError("matrix-H variant requires m > k.")
    if len(C_basis) != mk:
        raise ValueError(f"Expected |C_basis|=mk={mk}, got {len(C_basis)}.")

    E, Cf = attack_extension_and_companion(F, cfg.m)

    if fixed_U is not None:
        total_U = int(1)
        U_iter = iter([fixed_U])
    else:
        total_U = int(gaussian_binomial_int(F.order(), m_ell1, cfg.m))
        U_src = iter_all_U_grassmannian_rref(F, m_ell1, cfg.m)
        if cfg.max_U_guesses is not None:
            total_U = min(int(total_U), int(cfg.max_U_guesses))
            U_iter = islice(U_src, total_U)
        else:
            U_iter = U_src

    chart_src = list(combinations(range(cfg.m), s))
    if cfg.max_pivot_charts is not None:
        chart_src = chart_src[:int(cfg.max_pivot_charts)]

    pbar = tqdm(U_iter, total=total_U, desc="All U in Gr",
                unit="U", disable=not verbose)

    tried_U = 0
    for U in pbar:
        tried_U += 1
        if verbose:
            tqdm.write(f"  [U={tried_U}] trying {len(chart_src)} H charts")

        for chart_idx, J_tuple in enumerate(chart_src):
            J = list(J_tuple)
            try:
                _, K_mats_Fq, comp = kernel_basis_Fq_matrix_H(
                    F, C_basis, U, cfg.m, cfg.k, N, J)
            except Exception as exc:
                if verbose:
                    tqdm.write(f"    [H-chart {chart_idx}] setup failed: {exc}")
                continue

            if verbose:
                tqdm.write(f"    [H-chart {chart_idx}] J={J}, "
                           f"kernel_dim={len(K_mats_Fq)}")

            def _accept_rank1(_av, Z_E):
                y_local = vector(E, list(Z_E.row(0)))
                if y_local == 0:
                    return False
                V_local = reconstruct_V(F, y_local, cfg.m, N)
                return V_local.rank() == cfg.m

            alpha, Z_E, solve_stats = xl_rank1(
                K_mats_Fq, F, E,
                macaulay_cap_factor=cfg.macaulay_cap_factor,
                return_stats=True, verbose=verbose,
                all_t0=True, max_rank1=1, accept=_accept_rank1)

            if alpha is None:
                continue

            y = vector(E, list(Z_E.row(0)))
            if y == 0:
                continue
            V = reconstruct_V(F, y, cfg.m, N)
            if V.rank() < cfg.m:
                if verbose:
                    tqdm.write("    [x] Rejected: V column rank too low.")
                continue

            try:
                H = reconstruct_H_from_Z(E, Z_E, J, comp, cfg.m, cfg.k)
            except Exception as exc:
                if verbose:
                    tqdm.write(f"    [x] H reconstruction failed: {exc}")
                continue

            S_basis = [U * Ci * V for Ci in C_basis]
            dimS = span_dim_matrix_code(F, S_basis)
            stab_dim = left_stabilizer_dimension(F, S_basis)
            stable = verify_Cf_stability(F, Cf, S_basis)

            if verbose:
                tqdm.write(f"    Candidate: rank(V)={V.rank()}, "
                           f"dim(S)={dimS}, stab_dim={stab_dim}, "
                           f"Cf_stable={stable}")

            if cfg.accept_requires_stabilizer_dim and stab_dim < cfg.m:
                if verbose:
                    tqdm.write(f"    [x] Rejected: stab_dim={stab_dim} < m={cfg.m}.")
                continue
            if cfg.accept_requires_stability and not stable:
                if verbose:
                    tqdm.write("    [x] Rejected: stability check failed.")
                continue
            if cfg.accept_requires_dimS_mk and dimS != mk:
                if verbose:
                    tqdm.write(f"    [x] Rejected: dim(S)={dimS} != mk={mk}.")
                continue

            return {
                "success": True,
                "tried_U": tried_U,
                "chart_idx": chart_idx,
                "J": J,
                "U": U,
                "V": V,
                "H": H,
                "y": y,
                "alpha": alpha,
                "Z": Z_E,
                "kernel_dim_Fq": len(K_mats_Fq),
                "dimS": dimS,
                "stab_dim": stab_dim,
                "Cf_stable": stable,
                "solve_stats": solve_stats,
            }

    return {"success": False, "tried_U": tried_U}


# =============================================================
# Main
# =============================================================

if __name__ == "__main__" and not globals().get("EGMC_SUPPRESS_DEMO", False):
    q    = 2
    m    = 11
    k    = 5
    ell1 = 0
    ell2 = 2
    n    = m
    start = time.time()

    cfg = MatrixHAttackConfig(
        q=q, m=m, k=k, ell1=ell1, ell2=ell2,
        max_U_guesses=None,
        max_pivot_charts=None,
        macaulay_cap_factor=1,
        accept_requires_stabilizer_dim=True,
        accept_requires_stability=False,
        accept_requires_dimS_mk=True,
    )

    F, Esec, A_basis, G, eval_pts, gamma = gabidulin_matrix_basis(q, m, n, k)
    EGMC_public_basis, P, Q = random_rows_cols_transform(F, A_basis, ell1, ell2)

    print(f"EGMC instance: q={q}, k={k}, m={m}, ell1={ell1}, ell2={ell2}")
    print(f"  dim = {span_dim_matrix_code(F, EGMC_public_basis)}, "
          f"ambient = ({m+ell1}, {n+ell2})")

    print("\n--- Running guess-U-solve-V XL + FGLM attack ---")
    res = run_attack(EGMC_public_basis, cfg, verbose=True)

    if res["success"]:
        tqdm.write("\n=== FOUND VALID (U, V) ===")
        tqdm.write(f"  tried_U     = {res['tried_U']}")
        tqdm.write(f"  chart_idx   = {res['chart_idx']}")
        tqdm.write(f"  J           = {res['J']}")
        tqdm.write(f"  rank(V)     = {res['V'].rank()}")
        tqdm.write(f"  dimS        = {res['dimS']}")
        tqdm.write(f"  stab_dim    = {res['stab_dim']}")
        tqdm.write(f"  Cf_stable   = {res['Cf_stable']}")
        tqdm.write(f"  solve_stats = {res['solve_stats']}")
    else:
        tqdm.write("\n=== ATTACK FAILED ===")
        tqdm.write(f"  tried_U     = {res['tried_U']}")

    elapsed = time.time() - start
    print(f"\n--- Distinguisher worked in {elapsed:.2f} seconds ---")
