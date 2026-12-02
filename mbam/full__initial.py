import numpy as np
from relevon import Parameters

parameters = Parameters(
    values=np.array([
        # fill in numeric values matching parameter_names in full.py
    ]),
    model_id="full",
    metadata={
        "description": "Initial parameter guess",
        "source": "manual",
    },
)
