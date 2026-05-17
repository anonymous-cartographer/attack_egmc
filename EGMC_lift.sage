from sage.all import *

# ─── Utilities ───────────────────────────────────────

def compute_frobenius_matrix(F, E, q, m):
    """m×m matrix  Φ  for  x ↦ x^q  in the power basis of E."""
    alpha = E.gen()
    Phi = zero_matrix(F, m, m)
    for i in range(m):
        coeffs = pad_to_length(list(alpha ** (i * q)), m, F(0))
        Phi.set_column(i, vector(F, coeffs))
    return Phi


def col_to_E(E, col, m):
    return sum(E(col[s]) * E.gen() ** s for s in range(m))


def E_to_col(F, elem, m):
    return vector(F, pad_to_length(list(elem), m, F(0)))


# ─── Compressed code to E representation ─────────────────────────────

def matrix_code_to_Fqm(E, mats, m, ncols):
    rows = []
    for S in mats:
        rows.append(vector(E, [col_to_E(E, S.column(j), m)
                                for j in range(ncols)]))
    return rows


# ─── Evaluation vector recovery ─────────────────────────────────────

def find_evaluation_vector(F, E, fqm_rows, q, m, k, nprime):
    """
    Recover (g_1,…,g_{n'}) from the E-generator matrix of a [n',k]
    Gabidulin code.  Solves  ⟨h, σ^i(r)⟩ = 0  for  i = 1,…,k−1
    over F_q, where h generates the dual.
    """
    alpha = E.gen()

    # echelon basis
    G = Matrix(E, fqm_rows).echelon_form()
    basis = [G.row(i) for i in range(G.nrows()) if G.row(i) != 0][:k]
    assert len(basis) == k

    # dual generator
    h = Matrix(E, basis).right_kernel().basis()[0]

    # Frobenius constraints  (over F_q)
    eq_rows = []
    for i in range(1, k):
        qi = q ** i
        c = [sum(h[j] * basis[l][j] ** qi for j in range(nprime))
             for l in range(k)]
        for t in range(m):
            row = [F(0)] * (m * k)
            for l in range(k):
                for s in range(m):
                    prod = alpha ** (qi * s) * c[l]
                    row[l * m + s] += pad_to_length(list(prod), m, F(0))[t]
            eq_rows.append(vector(F, row))

    ker = (Matrix(F, eq_rows).right_kernel() if eq_rows
           else VectorSpace(F, m * k))

    for kv in ker.basis():
        lam = [sum(E(kv[l * m + s]) * alpha ** s for s in range(m))
               for l in range(k)]
        r = sum(lam[l] * basis[l] for l in range(k))
        if r == 0:
            continue
        moore = [vector(E, [x ** (q ** i) for x in r]) for i in range(k)]
        if Matrix(E, moore).rank() < k:
            continue
        pts = list(r)
        if Matrix(F, [pad_to_length(list(g), m, F(0)) for g in pts]).rank() >= nprime:
            return pts

    raise RuntimeError("Could not recover evaluation vector.")


# ─── Layer generators ────────────────────────────────────────────────

def lift_layer_generators(F, RC_basis, S_flat_mat, Phi, G0, k, m, nprime):
    """
    Returns  [F_0, …, F_{k-1}]  in the row-compressed code
    satisfying  F_i V0 = Φ^i G0.

    S_flat_mat:  mk × (m·n')  matrix whose j-th row is  vec(S_j).
    """
    layers = []
    mk = len(RC_basis)
    for i in range(k):
        target = vector(F, (Phi ** i * G0).list())
        c = S_flat_mat.solve_left(target)
        layers.append(sum(c[j] * RC_basis[j] for j in range(mk)))
    return layers


# ─── Frobenius constraint kernel ────────────────────────────────────

def frobenius_kernel(F, layers, Phi, k, m, N):
    rows = []
    for i in range(1, k):
        diff = layers[i] - Phi ** i * layers[0]
        for r in range(m):
            rows.append(diff.row(r))
    if not rows:
        return VectorSpace(F, N)
    return Matrix(F, rows).right_kernel()


# ═════════════════════════════════════════════════════════════════════
#  lift_gabidulin
# ═════════════════════════════════════════════════════════════════════

def lift_gabidulin(C_basis, U0, V0, cfg, verbose=True):
    """
    Lift a [k+1,k] seed  (U0, V0)  to the full [n,k] Gabidulin code.

    Returns dict with  success, U, V, eval_pts, Phi, …
    """
    F   = C_basis[0].base_ring()
    q, m, k = cfg.q, cfg.m, cfg.k
    M, N    = C_basis[0].nrows(), C_basis[0].ncols()
    mk      = m * k
    nprime  = k + 1

    if verbose:
        print(f"=== Lifting  q={q} m={m} k={k}  M={M} N={N} ===")

    E, Cf = attack_extension_and_companion(F, m)
    Phi   = compute_frobenius_matrix(F, E, q, m)

    # row-compressed  &  compressed bases
    RC  = [U0 * C for C in C_basis]
    S   = [R * V0 for R in RC]

    # flatten S for solving
    S_flat = Matrix(F, [vector(F, Si.list()) for Si in S])

    # recover evaluation vector
    S_E = matrix_code_to_Fqm(E, S, m, nprime)
    ev  = find_evaluation_vector(F, E, S_E, q, m, k, nprime)
    if verbose:
        print(f"  Eval vector recovered ({len(ev)} pts)")

    # build G0
    G0 = Matrix(F, m, nprime)
    for j in range(nprime):
        G0.set_column(j, E_to_col(F, ev[j], m))

    # layer generators
    layers = lift_layer_generators(F, RC, S_flat, Phi, G0, k, m, nprime)
    for i in range(k):
        assert layers[i] * V0 == Phi ** i * G0
    if verbose:
        print(f"  {k} layer generators")

    # valid-column space
    vspace = frobenius_kernel(F, layers, Phi, k, m, N)
    n_full = vspace.dimension()
    if verbose:
        print(f"  Valid column dim = {n_full}")

    # Im(V0) ⊆ vspace?
    if not all(V0.column(j) in vspace for j in range(nprime)):
        return {"success": False, "reason": "Im(V0) ⊄ valid space"}

    # assemble V
    vbasis = list(vspace.basis())
    V = Matrix(F, N, n_full)
    for j in range(n_full):
        V.set_column(j, vbasis[j])

    # full evaluation vector
    eval_full = [col_to_E(E, layers[0] * vbasis[j], m)
                 for j in range(n_full)]
    eval_rank = Matrix(F, [pad_to_length(list(g), m, F(0))
                            for g in eval_full]).rank()

    if verbose:
        # print(f"  dim(UCV)={dim_l}  Cf-stable={stab}  eval_rank={eval_rank}")
        print(f"  Lifted code: [{n_full},{k}] over F_{{{q}^{m}}}")

    return {
        "success": True,
        "U": U0, "V": V,
        "eval_pts": eval_full, "Phi": Phi, "Cf": Cf,
        "n_full": n_full, "eval_rank": eval_rank,
    }


# ═════════════════════════════════════════════════════════════════════
#  full_attack   =   Phase 1 (seed)  +  Phase 2 (lift)
# ═════════════════════════════════════════════════════════════════════

def full_attack(C_basis, cfg, verbose=True, n_workers=None):
    if verbose:
        print("─" * 50)
        print("Phase 1:  Punctured Code Recovery")
        print("─" * 50)
    if n_workers is not None and n_workers > 1:
        seed = run_attack_parallel(
            C_basis, cfg,
            n_workers=n_workers,
            verbose=verbose,
        )
    else:
        seed = run_attack(C_basis, cfg, verbose=verbose)
    if not seed["success"]:
        return {"success": False, "phase": 1, "seed": seed}

    if verbose:
        print(f"\nDistinguisher worked !  (tried {seed['tried_V']} V-guesses)\n")
        print("─" * 50)
        print("Phase 2:  Gabidulin extension")
        print("─" * 50)

    lift = lift_gabidulin(C_basis, seed["U"], seed["V"], cfg, verbose=verbose)
    if not lift["success"]:
        return {"success": False, "phase": 2, "seed": seed, "lift": lift}

    if verbose:
        print(f"\n attack succeeded:  "
              f"[{cfg.k+1},{cfg.k}] -> [{lift['n_full']},{cfg.k}]")

    return {"success": True, "seed": seed, "lift": lift,
            "U": lift["U"], "V": lift["V"],
            "eval_pts": lift["eval_pts"], "n_full": lift["n_full"]}
