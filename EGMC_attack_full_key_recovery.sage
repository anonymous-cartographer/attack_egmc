import time
EGMC_SUPPRESS_DEMO = True

load("EGMC_generator.sage")
load("EGMC_attack_guessV_solveU.sage")
load("EGMC_lift.sage")
start_time = time.time()

q    = 2
k    = 17
m    = 37
ell1 = 4
ell2 = 0
n    = m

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

res = full_attack(EGMC_public_basis, cfg)
if res["success"]:
    U = res["U"]
    V = res["V"]

    print("\nFinal U =")
    print(U)

    print("\nFinal V =")
    print(V)
else:
    print("Attack failed.")

# Calculate and print the duration
end_time = time.time()
duration = end_time - start_time
print(f"\n--- Full attack completed in {duration:.4f} seconds ---")
