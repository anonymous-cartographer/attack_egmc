# EGMC Attack Code

This directory contains the public Sage implementation of the two attack
directions used in the article:
- `guess-V-solve-U` recovers a short `[k+1,k]` Gabidulin puncture and then
  must run the lifting step to extend it to full length.
- `guess-U-solve-V` recovers a full column compression directly. It should not
  be passed to `EGMC_lift.sage`, because the returned code is already full size.

## Common setup
### Direction 1: Guess V, Solve U

Files used:

- `EGMC_attack_full_key_recovery.sage` : full distinguisher + extension

Run `EGMC_attack_full_key_recovery.sage` as it is, then the returns is the equivalent secret key of param set (2,17,37,4,0). It should be achievable in less than 10 minutes.
### Direction 2: Guess U, Solve V

Files used:

- `EGMC_attack_guessU_solveV.sage`: distinguisher 