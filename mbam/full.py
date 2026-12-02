from jax import config
config.update("jax_enable_x64", True)

parameter_names = [
    # "param_1",
    # "param_2",
]
n_params = len(parameter_names)

kwargs = dict(autodiff="jax")


def predict_record(params, record):
    """Return model prediction for a single record.

    Args:
        params: 1-D array of parameter values (length n_params).
        record: dict with the fields defined in your statistical configuration.

    Returns:
        Scalar or array prediction comparable to record["y_obs"].
    """
    raise NotImplementedError
