from tools.conditions import condition_a, condition_b, condition_c

def run_all_conditions(Nx_true, Ny_true, Nz_true, alb):
    print("Running Condition A...")
    # condition_a.test_condition_a(Nx_true, Ny_true, Nz_true, alb)

    print("Running Condition B...")
    # condition_b.test_condition_b(Nx_true, Ny_true, Nz_true, alb)

    print("Running Condition C...")
    condition_c.test_condition_c(Nx_true, Ny_true, Nz_true, alb)
