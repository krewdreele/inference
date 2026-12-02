import numpy as np
from relevon import Dataset

# A Dataset wraps observed values with provenance metadata.
# values should be a list of observations aligned with the records in your
# statistical configuration.
dataset = Dataset(
    values=[
        # np.array([...]),    # one entry per record
    ],
    statistical_configuration="nominal",
    metadata={
        "description": "",
        "source": "manual",
    },
)
