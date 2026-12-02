from relevon import parameter_reduction


@parameter_reduction(
    source_model="full",                  # ← replace with source model ID
    target_model="target_model",          # ← replace with target model ID
)
def parameter_map(params):
    """Map from the source model's parameter space to the target's.

    The core MBAM reduction step: the source model has more parameters than the
    target, and this function implements the limit that collapses them.

    Return the target model's parameter *values*. The target model ID comes from
    the declaration above and is deliberately not repeated here — a target named
    in two places is a target that can disagree in two places.
    """
    theta = params.values
    # Example: drop the last parameter.
    return theta[:-1]
