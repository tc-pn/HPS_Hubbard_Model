def val_init_params(M: int, Nup: int, Ndown: int):
    if M <= 0:
        raise ValueError("M must be positive")

    if not (0 <= Nup <= M):
        raise ValueError("Nup must be between 0 and M")

    if not (0 <= Ndown <= M):
        raise ValueError("Ndown must be between 0 and M")

