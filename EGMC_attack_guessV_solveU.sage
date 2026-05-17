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


# =============================================================
# 1. Kernel computation over F_q
# =============================================================

def kernel_basis_Fq(F, C_basis, V, nprime, m_ell1):
    """
    Build the linearised coefficient matrix A over F_q and compute
    its right kernel over F_q.

    Mathematical justification:
        A has entries in F_q.  For any field extension E/F_q,
        ker_E(A) = ker_{F_q}(A) otimes_{F_q} E,
        so dim_{F_q}(ker_{F_q}(A)) = dim_E(ker_E(A)).
        A basis of ker_{F_q}(A) is therefore also an E-basis of ker_E(A).

    Returns (A_Fq, K_mats_Fq) where K_mats_Fq are reshaped
    kernel-basis vectors as nprime x m_ell1 matrices over F_q.
    """
    mk = len(C_basis)
    Nw = nprime * m_ell1

    A = Matrix(F, mk, Nw)
    for i, Ci in enumerate(C_basis):
        Di = Ci * V                        # (m+ell1) x (k+1) over F_q
        for j in range(nprime):
            base = j * m_ell1
            for s in range(m_ell1):
                A[i, base + s] = Di[s, j]

    K_vecs = A.right_kernel().basis()       # kernel over F_q
    K_mats = [Matrix(F, nprime, m_ell1, list(v)) for v in K_vecs]
    return A, K_mats


# =============================================================
# 2. Direct Macaulay matrix construction over F_q
# =============================================================

def _quad_index(s, t, n):
    """Flat index of monomial a_s*a_t (s <= t) among n*(n+1)/2 quadratics."""
    return s * (2 * n - s - 1) // 2 + t


def build_macaulay_direct(F, K0, Kv, n_eq_cap):
    n_vars = len(Kv)
    if n_vars == 0:
        return None, 0, 1

    nprime  = K0.nrows()
    m_ell1  = K0.ncols()
    n_mons  = 1 + n_vars + n_vars * (n_vars + 1) // 2
    qbase   = 1 + n_vars          # first quadratic column

    # ---- enumerate and shuffle minor indices ----
    minor_idx = [(a, b, c, d)
                 for a in range(nprime) for b in range(a + 1, nprime)
                 for c in range(m_ell1) for d in range(c + 1, m_ell1)]
    _random.shuffle(minor_idx)

    # ---- precompute per-kernel-matrix "corner" vectors ----
    # For each kernel matrix index t and each minor m, store the
    # four matrix entries K_t[a_m, c_m], K_t[b_m, d_m], etc.
    n_eq = min(len(minor_idx), n_eq_cap)
    minor_idx = minor_idx[:n_eq]

    # K0 corners
    K0_ac = [K0[m[0], m[2]] for m in minor_idx]
    K0_bd = [K0[m[1], m[3]] for m in minor_idx]
    K0_ad = [K0[m[0], m[3]] for m in minor_idx]
    K0_bc = [K0[m[1], m[2]] for m in minor_idx]

    # Kv corners — list-of-lists  Kv_ac[s][i], etc.
    Kv_ac = [[Kv[s][m[0], m[2]] for m in minor_idx] for s in range(n_vars)]
    Kv_bd = [[Kv[s][m[1], m[3]] for m in minor_idx] for s in range(n_vars)]
    Kv_ad = [[Kv[s][m[0], m[3]] for m in minor_idx] for s in range(n_vars)]
    Kv_bc = [[Kv[s][m[1], m[2]] for m in minor_idx] for s in range(n_vars)]

    # ---- build Macaulay matrix column by column ----
    # Flat list for fast Matrix construction
    mac_data = [F(0)] * (n_eq * n_mons)

    for i in range(n_eq):
        off = i * n_mons
        # constant
        mac_data[off] = K0_ac[i] * K0_bd[i] - K0_ad[i] * K0_bc[i]

        # linear in a_s
        for s in range(n_vars):
            mac_data[off + 1 + s] = (
                Kv_ac[s][i] * K0_bd[i] + K0_ac[i] * Kv_bd[s][i]
              - Kv_ad[s][i] * K0_bc[i] - K0_ad[i] * Kv_bc[s][i])

        # quadratic a_s^2
        for s in range(n_vars):
            qi = _quad_index(s, s, n_vars)
            mac_data[off + qbase + qi] = (
                Kv_ac[s][i] * Kv_bd[s][i] - Kv_ad[s][i] * Kv_bc[s][i])

        # quadratic a_s * a_t  (s < t)
        for s in range(n_vars):
            sac = Kv_ac[s][i]; sbd = Kv_bd[s][i]
            sad = Kv_ad[s][i]; sbc = Kv_bc[s][i]
            for t in range(s + 1, n_vars):
                qi = _quad_index(s, t, n_vars)
                mac_data[off + qbase + qi] = (
                    sac * Kv_bd[t][i] + Kv_ac[t][i] * sbd
                  - sad * Kv_bc[t][i] - Kv_ad[t][i] * sbc)

    Mac = Matrix(F, n_eq, n_mons, mac_data)
    # drop all-zero rows
    nonzero = [i for i in range(n_eq) if Mac.row(i) != 0]
    if not nonzero:
        return None, n_vars, n_mons
    Mac = Mac.matrix_from_rows(nonzero)

    return Mac, n_vars, n_mons


# =============================================================
# 3. FGLM eigenvalue solver over F_q
# =============================================================

def fglm_solve_from_macaulay(F, E, d, Mac):
    """
    Solve the residual degree-2 system via FGLM-style eigenvalues.

    """
    if d == 0:
        return [[] ]

    n_mons = Mac.ncols()
    n_low  = 1 + d                        # {1, c_0, ..., c_{d-1}}
    n_high = n_mons - n_low               # degree-2 monomials

    Mac_low  = Mac.matrix_from_columns(range(n_low))
    Mac_high = Mac.matrix_from_columns(range(n_low, n_mons))

    # Step 2: reduction matrix R  (n_high x n_low)
    try:
        R = Mac_high.solve_right(-Mac_low)
    except ValueError:
        return None

    # Step 3: multiplication-by-c_0 matrix  (n_low x n_low) over F
    #
    # low monomials: 0->1, 1->c_0, 2->c_1, ..., d->c_{d-1}
    # c_0 * low_mon[l]:
    #   l=0  ->  c_0          (low index 1)
    #   l>=1 ->  c_0 * c_{l-1}  (high monomial; quad_index(0, l-1, d) = l-1)
    M = Matrix(F, n_low, n_low)
    M[1, 0] = F(1)                         # c_0 * 1 = c_0
    for l in range(1, n_low):
        high_idx = l - 1                    # c_0 * c_{l-1}
        for k in range(n_low):
            M[k, l] = R[high_idx, k]

    # Step 4: eigenvalue extraction
    Mt = M.transpose()
    chi = Mt.charpoly('x')
    chi_E = chi.change_ring(E)
    roots = chi_E.roots()

    if not roots:
        return []

    Mt_E = Mt.change_ring(E)
    Id = identity_matrix(E, n_low)
    solutions = []

    for lam, _mult in roots:
        ker = (Mt_E - lam * Id).right_kernel().basis()
        for v in ker:
            if v[0] == 0:
                continue
            v_n = v / v[0]
            sol = [E(v_n[j + 1]) for j in range(d)]
            solutions.append(sol)

    return solutions


# =============================================================
# Rank-1 solver
# =============================================================

def xl_rank1(K_mats_Fq, F, E,
             return_stats=False, verbose=False,
             all_t0=True, max_rank1=1, accept=None):
    """
    Solve for a rank-1 element in span_E{K_1,...,K_r} using XL
    linearisation + FGLM-style + eigenvalue residual solve.
    """
    r = len(K_mats_Fq)
    stats = {"r": r, "solver": "xl_fglm_fast",
             "t0_solved": None, "linearization_nullity": None,
             "residual_vars": None}

    if r == 0:
        return (None, None, stats) if return_stats else (None, None)

    nprime  = K_mats_Fq[0].nrows()
    m_ell1  = K_mats_Fq[0].ncols()

    # Pre-compute K_mats over E (only used for final W assembly)
    K_mats_E = [K.change_ring(E) for K in K_mats_Fq]

    found = []
    t0_list = list(range(r)) if all_t0 else [0]

    for t0 in t0_list:
        # ---- variable setup ----
        var_idx = [i for i in range(r) if i != t0]
        n_vars  = len(var_idx)

        if n_vars == 0:
            W_E = K_mats_E[t0]
            if W_E != 0 and W_E.rank() == 1:
                av = vector(E, [E(1) if i == t0 else E(0) for i in range(r)])
                if accept is None or accept(av, W_E):
                    stats["t0_solved"] = t0
                    stats["linearization_nullity"] = 0
                    found.append((av, W_E))
            if found:
                break
            continue

        n_mons = 1 + n_vars + n_vars * (n_vars + 1) // 2

        # ==== Phase A: degree-2 Macaulay over F_q ====
        K0 = K_mats_Fq[t0]
        Kv = [K_mats_Fq[s] for s in var_idx]

        Mac, _, _ = build_macaulay_direct(F, K0, Kv, n_mons)
        if Mac is None or Mac.nrows() == 0:
            continue

        # split constant column from the rest
        rhs_col = Mac.column(0)
        LHS = Mac.matrix_from_columns(range(1, n_mons))

        try:
            x_part = LHS.solve_right(-rhs_col)
        except ValueError:
            if verbose:
                tqdm.write(f"    [XL] t0={t0}: inconsistent => skip")
            continue

        ker_basis = LHS.right_kernel().basis()
        nullity   = len(ker_basis)

        if verbose:
            tqdm.write(f"    [XL] t0={t0}: Mac {Mac.nrows()}x{Mac.ncols()} | "
                       f"nullity={nullity}")

        # ---- nullity = 0: unique solution ----
        if nullity == 0:
            alpha_E = [E(0)] * r
            alpha_E[t0] = E(1)
            for s in range(n_vars):
                alpha_E[var_idx[s]] = E(x_part[s])

            av  = vector(E, alpha_E)
            W_E = sum(av[t] * K_mats_E[t] for t in range(r) if av[t] != 0)
            if W_E != 0 and W_E.rank() == 1:
                if accept is None or accept(av, W_E):
                    stats.update(t0_solved=t0, linearization_nullity=0)
                    found.append((av, W_E))
            if found:
                break
            continue

        # ==== Phase B: residual FGLM eigenvalue solve ====
        d = nullity
        stats.update(linearization_nullity=d, residual_vars=d)

        if verbose:
            tqdm.write(f"    [FGLM] t0={t0}: Phase B — {d}-var FGLM")

        # Build W0 and Wj (residual constant / variable matrices) over F_q
        # W0 = K_{t0} + sum_s x_part[s] * Kv[s]
        # Wj = sum_s ker_basis[j][s] * Kv[s]
        #
        # Use flattened matrix arithmetic for speed.
        flat_len = nprime * m_ell1
        Kv_flat  = Matrix(F, n_vars, flat_len,
                          [Kv[s].list() for s in range(n_vars)])

        # degree-1 slice of x_part / ker_basis
        p_vec    = vector(F, [x_part[s] for s in range(n_vars)])
        W0_flat  = vector(F, K0.list()) + p_vec * Kv_flat
        W0       = Matrix(F, nprime, m_ell1, list(W0_flat))

        Wj_list = []
        for j in range(d):
            bj = vector(F, [ker_basis[j][s] for s in range(n_vars)])
            Wj_flat = bj * Kv_flat
            Wj_list.append(Matrix(F, nprime, m_ell1, list(Wj_flat)))

        # degree-2 Macaulay of residual system over F_q
        n_mons_c = 1 + d + d * (d + 1) // 2
        Mac_c, _, _ = build_macaulay_direct(F, W0, Wj_list, n_mons_c)

        if Mac_c is None or Mac_c.nrows() == 0:
            # no constraints: try particular solution
            alpha_E = [E(0)] * r
            alpha_E[t0] = E(1)
            for s in range(n_vars):
                alpha_E[var_idx[s]] = E(x_part[s])
            av  = vector(E, alpha_E)
            W_E = sum(av[t] * K_mats_E[t] for t in range(r) if av[t] != 0)
            if W_E != 0 and W_E.rank() == 1:
                if accept is None or accept(av, W_E):
                    stats["t0_solved"] = t0
                    found.append((av, W_E))
            if found:
                break
            continue

        # FGLM eigenvalue solve
        try:
            sols = fglm_solve_from_macaulay(F, E, d, Mac_c)
            if sols is None:
                if verbose:
                    tqdm.write(f"    [FGLM] t0={t0}: reduction failed")
                continue
        except Exception as exc:
            if verbose:
                tqdm.write(f"    [FGLM] t0={t0}: FGLM failed: {exc}")
            continue

        if verbose:
            tqdm.write(f"    [FGLM] t0={t0}: {len(sols)} eigenvalue solutions")

        for sol in sols:
            alpha_E = [E(0)] * r
            alpha_E[t0] = E(1)
            for s in range(n_vars):
                val = E(x_part[s])
                for j in range(d):
                    val += sol[j] * E(ker_basis[j][s])
                alpha_E[var_idx[s]] = val

            av  = vector(E, alpha_E)
            W_E = sum(av[t] * K_mats_E[t] for t in range(r) if av[t] != 0)
            if W_E == 0 or W_E.rank() != 1:
                continue
            if accept is not None and not accept(av, W_E):
                continue
            stats["t0_solved"] = t0
            found.append((av, W_E))
            if len(found) >= max_rank1:
                break

        if len(found) >= max_rank1:
            break

    # ---- return ----
    if max_rank1 == 1:
        if found:
            return (found[0][0], found[0][1], stats) if return_stats \
                   else (found[0][0], found[0][1])
        return (None, None, stats) if return_stats else (None, None)
    return (found, stats) if return_stats else found


# =============================================================
# Rank-1 factorisation
# =============================================================

def factor_rank1(W):
    E = W.base_ring()
    R, C = W.nrows(), W.ncols()
    pivot = None
    for i in range(R):
        for j in range(C):
            if W[i, j] != 0:
                pivot = (i, j); break
        if pivot:
            break
    if pivot is None:
        raise ValueError("W is zero.")
    i0, j0 = pivot
    u = vector(E, list(W.row(i0)))
    h = vector(E, [W[i, j0] / u[j0] for i in range(R)])
    return h, u


# =============================================================
# Field / companion reconstruction 
# =============================================================

def E_to_F_column(F, x, m):
    coeffs = pad_to_length(x.list(), m, F(0))
    return vector(F, coeffs)


def reconstruct_U(F, u_vec_E, m, m_ell1):
    U = Matrix(F, m, m_ell1)
    for s in range(m_ell1):
        U.set_column(s, E_to_F_column(F, u_vec_E[s], m))
    return U


def companion_matrix_from_monic_poly(F, f):
    m = f.degree()
    coeffs = pad_to_length(f.list(), m + 1, F(0))[:m + 1]
    C = zero_matrix(F, m, m)
    for i in range(m - 1):
        C[i + 1, i] = F(1)
    for i in range(m):
        C[i, m - 1] = -F(coeffs[i])
    return C


def attack_extension_and_companion(F, m, name="a_attack"):
    E = F.extension(m, name=name)
    Cf = companion_matrix_from_monic_poly(F, E.modulus())
    return E, Cf


def verify_Cf_stability(F, Cf, S_basis_mats):
    S_basis = rowspace_basis_mats(F, S_basis_mats)
    B, rankB = membership_precompute(F, S_basis)
    for S in S_basis:
        v = vector(F, (Cf * S).list())
        if not is_in_span(B, rankB, v):
            return False
    return True


# =============================================================
# Grassmannian enumeration
# =============================================================

def gaussian_binomial_int(q, N, r):
    q = ZZ(q); N = ZZ(N); r = ZZ(r)
    num = den = ZZ(1)
    for i in range(int(r)):
        num *= q**N - q**i
        den *= q**r - q**i
    return int(num // den)


def iter_all_V_grassmannian_rref(F, N, r):
    N = int(N); r = int(r)
    cols = list(range(N))
    for pivots in combinations(cols, r):
        pivots = list(pivots)
        free_cols = [j for j in cols if j not in pivots]
        var_positions = []
        for j in free_cols:
            for i in range(r):
                if pivots[i] < j:
                    var_positions.append((i, j))
        d = len(var_positions)
        for v in VectorSpace(F, d):
            R = zero_matrix(F, r, N)
            for i in range(r):
                R[i, pivots[i]] = F(1)
            for t in range(d):
                i, j = var_positions[t]
                R[i, j] = v[t]
            yield R.transpose()


# =============================================================
# Config + attack driver
# =============================================================

@dataclass(frozen=True)
class AttackConfig:
    q: int
    m: int
    k: int
    ell1: int
    ell2: int
    max_V_guesses: int = None
    accept_requires_stability: bool = True
    accept_requires_dimS_mk: bool = True


def run_attack(C_basis, cfg: AttackConfig, verbose=True):
    F = C_basis[0].base_ring()

    nprime = cfg.k + 1
    mk     = cfg.m * cfg.k
    m_ell1 = cfg.m + cfg.ell1
    N      = cfg.m + cfg.ell2

    if len(C_basis) != mk:
        raise ValueError(f"Expected |C_basis|=mk={mk}, got {len(C_basis)}.")

    E, Cf = attack_extension_and_companion(F, cfg.m, name="a_attack")

    total_V = gaussian_binomial_int(F.order(), N, nprime)
    V_src = iter_all_V_grassmannian_rref(F, N, nprime)

    if cfg.max_V_guesses is not None:
        total_V = min(int(total_V), int(cfg.max_V_guesses))
        V_iter = islice(V_src, total_V)
    else:
        V_iter = V_src

    pbar = tqdm(V_iter, total=total_V, desc="All V in Gr",
                unit="V", disable=not verbose)

    tried = 0
    for V in pbar:
        tried += 1

        # 1. Kernel over F_q
        _, K_mats_Fq = kernel_basis_Fq(F, C_basis, V, nprime, m_ell1)

        # 2. XL + FGLM solve (all over F_q)
        alpha, W, solve_stats = xl_rank1(
            K_mats_Fq, F, E,
            return_stats=True, verbose=verbose,
            all_t0=True, max_rank1=1, accept=None)

        if alpha is None:
            continue

        if verbose:
            tqdm.write(f"  [V={tried}] >>> SOLVED. "
                       f"t0={solve_stats.get('t0_solved')}, "
                       f"nullity={solve_stats.get('linearization_nullity')}")

        # 3. Factor and verify
        try:
            h, u = factor_rank1(W)
        except Exception as e:
            if verbose:
                tqdm.write(f"    [x] Factorization error: {e}")
            continue

        U = reconstruct_U(F, u, cfg.m, m_ell1)
        if U.rank() < cfg.m:
            if verbose:
                tqdm.write("    [x] Rejected: U rank too low.")
            continue

        S_basis = [U * Ci * V for Ci in C_basis]
        dimS    = span_dim_matrix_code(F, S_basis)
        stable  = verify_Cf_stability(F, Cf, S_basis)

        if verbose:
            tqdm.write(f"    Candidate: dim(S)={dimS}, Stable={stable}")

        if cfg.accept_requires_stability and not stable:
            if verbose:
                tqdm.write("    [x] Rejected: stability check failed.")
            continue
        if cfg.accept_requires_dimS_mk and dimS != mk:
            if verbose:
                tqdm.write(f"    [x] Rejected: dim(S)={dimS} != mk={mk}.")
            continue

        return {
            "success": True, "tried_V": tried,
            "V": V, "U": U, "h": h, "u": u,
            "alpha": alpha, "W": W,
            "kernel_dim_Fq": len(K_mats_Fq),
            "dimS": dimS, "Cf_stable": stable,
            "solve_stats": solve_stats,
        }

    return {"success": False, "tried_V": tried}


# =============================================================
# Main
# =============================================================

if __name__ == "__main__" and not globals().get("EGMC_SUPPRESS_DEMO", False):
    q    = 2
    m    = 37
    k    = 17
    ell1 = 4
    ell2 = 0
    n    = m
    # start = time.time()

    cfg = AttackConfig(
        q=q, m=m, k=k, ell1=ell1, ell2=ell2,
        max_V_guesses=None,
        accept_requires_stability=True,
        accept_requires_dimS_mk=True,
    )

    F, Esec, A_basis, G, eval_pts, gamma = gabidulin_matrix_basis(q, m, n, k)
    EGMC_public_basis, P, Q = random_rows_cols_transform(F, A_basis, ell1, ell2)

    print(f"EGMC instance: q={q}, k={k}, m={m}, ell1={ell1}, ell2={ell2}")
    print(f"  dim = {span_dim_matrix_code(F, EGMC_public_basis)}, "
          f"ambient = ({m+ell1}, {n+ell2})")

    print("\n--- Running guess-V-solve-U XL + FGLM attack ---")
    res = run_attack(EGMC_public_basis, cfg, verbose=True)

    if res["success"]:
        tqdm.write("\n=== FOUND VALID (U, V) ===")
        tqdm.write(f"  tried_V     = {res['tried_V']}")
        tqdm.write(f"  dimS        = {res['dimS']}")
        tqdm.write(f"  Cf_stable   = {res['Cf_stable']}")
        tqdm.write(f"  solve_stats = {res['solve_stats']}")
    else:
        tqdm.write("\n=== ATTACK FAILED ===")
        tqdm.write(f"  tried_V     = {res['tried_V']}")

    # elapsed = time.time() - start
    # print(f"\n--- Distinguisher worked in {elapsed:.2f} seconds ---")
