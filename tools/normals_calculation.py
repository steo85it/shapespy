# tools/normals_calculation.py

from tools.align_normals.old.normals2 import normals_from_images, normals_from_images_normalized


def calculate_normals_from_brightness_stack(albedo_array, brightness_stack, sazim3, salt3,
                                            Nx_prior=None, Ny_prior=None, Nz_prior=None,
                                            lambda_prior=0, lambda_norm=1e-3, max_iter=5, tol=1e-4):
    """Calculate normals from brightness stack with Sun angles."""
    Nx, Ny, Nz, Nx_sigma, Ny_sigma, Nz_sigma = normals_from_images_normalized(
                                                                alb=albedo_array,
                                                                dr3=brightness_stack.transpose(1, 2, 0),
                                                                sazim3=sazim3.transpose(1, 2, 0),
                                                                salt3=salt3.transpose(1, 2, 0),
                                                                max_iter=max_iter,
                                                                tol=tol,
                                                                Nx_prior = Nx_prior,
                                                                Ny_prior = Ny_prior,
                                                                Nz_prior = Nz_prior,
                                                                lambda_prior = lambda_prior,
                                                                # lambda_norm = lambda_norm
                                                            )

    # Nx, Ny, Nz = normals_from_2_images(
    #     alb=albedo_array,
    #     dr3=brightness_stack.transpose(1, 2, 0),
    #     sazim3=sazim3.transpose(1, 2, 0),
    #     salt3=salt3.transpose(1, 2, 0),
    #     max_iter=max_iter,
    # )

    return Nx, Ny, Nz, Nx_sigma, Ny_sigma, Nz_sigma


def calculate_normals_from_hillshades(albedo_array, hillshade_stack, sazim3, salt3,
                                      Nx_prior=None, Ny_prior=None, Nz_prior=None,
                                      lambda_prior=0, max_iter=5):
    """Calculate normals from simulated hillshades using uniform Sun angles per image."""
    Nx, Ny, Nz = normals_from_images(
        alb=albedo_array,
        dr3=hillshade_stack.transpose(1, 2, 0),
        sazim3=sazim3.transpose(1, 2, 0),
        salt3=salt3.transpose(1, 2, 0),
        max_iter=max_iter,
        Nx_prior = Nx_prior,
        Ny_prior = Ny_prior,
        Nz_prior = Nz_prior,
        lambda_prior = lambda_prior
    )


    # Nx, Ny, Nz = normals_from_2_images(
    #     alb=albedo_array,
    #     dr3=hillshade_stack.transpose(1, 2, 0),
    #     sazim3=sazim3.transpose(1, 2, 0),
    #     salt3=salt3.transpose(1, 2, 0),
    #     max_iter=max_iter,
    # )

    return Nx, Ny, Nz
