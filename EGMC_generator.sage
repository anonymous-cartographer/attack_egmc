###############################################################################
# EGMC + Random matrix code generator
###############################################################################

# ---------------------------- Utilities --------------------------------------

def pad_to_length(lst, L, zero):
    """Pad/truncate list to length L."""
    return (lst + [zero] * max(0, L - len(lst)))[:L]

def span_dim_matrix_code(F, basis_mats):
    """dim_F(span(basis_mats)) by flattening matrices into vectors."""
    if not basis_mats:
        return 0
    rows = [vector(F, M.list()) for M in basis_mats]
    return Matrix(F, rows).rank()

def sample_uniform_GL(F, d, max_tries=100000):
    """
    Uniform random invertible d×d matrix over F by rejection sampling.
    Uniform over all matrices conditioned on invertible => uniform over GL_d(F).
    """
    for _ in range(max_tries):
        A = random_matrix(F, d, d)
        if A.det() != 0:
            return A
    raise RuntimeError(f"Failed to sample an invertible {d}x{d} matrix.")

# --------------------- EGMC secret code generation ---------------------------

def sample_random_Fq_basis_of_extension(F, E):
    """
    Sample a uniformly random Fq-basis gamma of E over F via random change of basis.

    Returns:
      gamma    : list of m elements of E forming an F-basis
      B_inv    : inverse of change-of-basis matrix so that c_gamma = B_inv * c_power
    """
    m = E.degree()
    z = E.gen()
    power_basis = [z**i for i in range(m)]

    B = sample_uniform_GL(F, m)
    B_inv = B.inverse()

    gamma = []
    for j in range(m):
        gamma_j = sum(B[i, j] * power_basis[i] for i in range(m))
        gamma.append(gamma_j)

    return gamma, B_inv

def sample_Fq_independent_elements(F, E, n, max_tries=100000):
    """
    Sample n elements in E that are F-linearly independent.
    Checks independence using coordinates in the power basis.
    """
    m = E.degree()
    pts = []
    M = Matrix(F, m, 0)  # columns = coordinate vectors in F^m

    for _ in range(max_tries):
        if len(pts) == n:
            return pts

        x = E.random_element()
        if x == 0:
            continue

        c_power = pad_to_length(x.list(), m, F(0))
        col = Matrix(F, m, 1, c_power)
        M_new = M.augment(col)

        if M_new.rank() == M.ncols() + 1:
            pts.append(x)
            M = M_new

    raise RuntimeError("Failed to sample enough F-linearly independent elements.")

def gabidulin_matrix_basis(q, m, n, k, F_name="a", E_name="z",
                           max_tries_outer=50, max_tries_eval=100000):
    """
    Distribution-faithful Gabidulin matrix-code basis (dimension mk over F_q).
    Returns:
      F, E, A_basis, G, eval_points, gamma
    """
    if n > m:
        raise ValueError("Require n <= m for standard Gabidulin construction.")
    if k > n:
        raise ValueError("Require k <= n for a [n,k] Gabidulin code.")

    F = GF(q, name=F_name)
    R_ext = PolynomialRing(F, "X_gen")
    f_ext = R_ext.irreducible_element(m, algorithm="random").monic()
    E = F.extension(f_ext, name=E_name)

    for _ in range(max_tries_outer):
        # Random basis gamma and coordinate converter c_gamma = B_inv * c_power
        gamma, B_inv = sample_random_Fq_basis_of_extension(F, E)

        def coords_gamma(x):
            c_power = pad_to_length(x.list(), m, F(0))
            return B_inv * vector(F, c_power)

        # Random evaluation points (Fq-independent)
        eval_points = sample_Fq_independent_elements(F, E, n, max_tries=max_tries_eval)

        # Gabidulin generator matrix over E: G_{i,j} = g_j^(q^i)
        G = Matrix(E, k, n, lambda i, j: eval_points[j] ** (q**i))

        # Build F-basis of Psi_gamma(C): {Psi(beta * row_i)} for beta in gamma, i in [0..k-1]
        A_basis = []
        for i in range(k):
            row_i = list(G.row(i))  # length n over E
            for beta in gamma:
                v = [beta * x for x in row_i]              # in E^n
                cols = [coords_gamma(vj) for vj in v]      # n vectors in F^m
                A_basis.append(Matrix(F, m, n, lambda r, c: cols[c][r]))

        if len(A_basis) == m * k and span_dim_matrix_code(F, A_basis) == m * k:
            return F, E, A_basis, G, eval_points, gamma

    raise RuntimeError("Failed to construct a full-rank matrix Gabidulin basis.")

def random_rows_cols_transform(F, A_basis, ell1, ell2):
    """
    EGMC Random Rows-and-Columns transform:
      P in GL_{m+ell1}(F), Q in GL_{n+ell2}(F)
      basis element A -> P * [[A, R],[Rp, Rpp]] * Q
    Returns:
      B_basis, P, Q
    """
    if not A_basis:
        raise ValueError("Empty basis.")

    m = A_basis[0].nrows()
    n = A_basis[0].ncols()

    P = sample_uniform_GL(F, m + ell1)
    Q = sample_uniform_GL(F, n + ell2)

    B_basis = []
    for A in A_basis:
        R   = random_matrix(F, m,    ell2)
        Rp  = random_matrix(F, ell1, n)
        Rpp = random_matrix(F, ell1, ell2)
        Mpad = block_matrix(F, [[A,  R],
                                [Rp, Rpp]])
        B_basis.append(P * Mpad * Q)

    if span_dim_matrix_code(F, B_basis) != span_dim_matrix_code(F, A_basis):
        raise RuntimeError("Dimension changed after padding/scrambling.")

    return B_basis, P, Q

# ------------------ Random code ---------------------

def random_matrix_code_basis_uniform(F, M, N, dim, max_tries=100000):
    """
    Uniform random dim-dimensional F-linear subspace of F^{M×N}.
    Returns a list of 'dim' basis matrices.
    """
    MN = M * N
    if dim > MN:
        raise ValueError(f"Need dim <= M*N. Got dim={dim}, M*N={MN}.")

    for _ in range(max_tries):
        G = random_matrix(F, dim, MN)
        if G.rank() != dim:
            continue
        basis = [Matrix(F, M, N, list(G.row(i))) for i in range(dim)]
        if span_dim_matrix_code(F, basis) == dim:
            return basis

    raise RuntimeError("Failed to sample a full-rank random code basis.")

# ---------------------------- Sampling ---------------------------------------

def random_codeword_from_basis(F, basis_mats):
    """Random F-linear combination of basis matrices."""
    if not basis_mats:
        raise ValueError("Empty basis.")
    M = basis_mats[0].nrows()
    N = basis_mats[0].ncols()
    X = zero_matrix(F, M, N)
    for B in basis_mats:
        X += F.random_element() * B
    return X
