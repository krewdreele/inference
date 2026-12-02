# This is the workspace's only statistical configuration, so commands resolve
# to it without --statistical-configuration. The name is not what makes that
# work -- being the only one is. Add a second configuration here and commands
# will start asking which to use, whatever the two are called.

# Each record is an object passed to predict_record
# Add one entry per observation / experimental condition / computation.
records = [
    # {"t": 1.0, "dose": ...},
]

# Passed as kwargs to the backend alongside model kwargs.
# prediction_layout describes the shape/structure of predict_record's output.
# The covariance structure can be passed in several ways,
# see the relevon documentation for more details and options
kwargs = dict(

    prediction_layout=[
        # integers,   # number of predictions produced for each record in records
    ],

    # Optional covariance structure (assumed to be identity if ommited)
    #   "weights":        list[float]   — relative weights per observation
    #   "sigma":          list[float]   — per-observation standard deviations
    #   "apply_W":        Callable      — applies covariance matrix to a vector
    #   "whiten":         Callable      — whitening transform
    #   "whiten_t":       Callable      — transpose whitening transform
    #   "studentize":     Callable      — studentization transform

    # Optionally provide a routine to calculate the normalization of the log-likelihood
    #   "loglik_norm":    Callable      — log-likelihood normalization term
)


# --- Plotting hooks (both optional) --------------------------------------
# `relevon plot predictions` needs to know where each prediction sits on the
# x axis. It infers that from the records above when it can — a bare scalar, a
# bare array, or a single-key mapping all work with no code from you. Define a
# hook only when inference cannot reach your abscissa.

# Return one x value per prediction this record emits. `series` is optional and
# splits values into separate traces.
# def plot_record(record):
#     return {"x": [record["t"]], "series": record.get("dose")}

# Full control: return a Plotly figure dict. `observed` is the overlay dataset
# vector, or None. A figure is plain JSON — building it by hand, as below, needs
# no plotly import.
# def plot_predictions(values, records, observed=None):
#     traces = [{"type": "scatter", "mode": "lines", "name": "predicted",
#                "x": [r["t"] for r in records], "y": list(values)}]
#     if observed is not None:
#         traces.append({"type": "scatter", "mode": "markers", "name": "observed",
#                        "x": [r["t"] for r in records], "y": list(observed)})
#     return {"data": traces, "layout": {"xaxis": {"title": {"text": "t"}}}}
