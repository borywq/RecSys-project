"""Display experiment tables with horizontal bar charts."""

import matplotlib.pyplot as plt
from IPython.display import display


def display_bars(table, *panels, labels=(), title=None, interval=None):
    """Display a table and plot panels specified as (axis label, columns).

    Row labels come from the index unless label columns are supplied.
    An interval supplies the lower and upper columns for a single-series panel.
    """
    display(table)
    if table.empty:
        return

    data = table.set_index(list(labels)) if labels else table
    row_labels = [
        " · ".join(map(str, row)) if isinstance(row, tuple) else str(row)
        for row in data.index
    ]
    if not panels:
        panels = ((data.columns.name or "Значение", list(data.columns)),)

    height = max(2.6, len(data) * (0.25 + 0.09 * max(len(columns) for _, columns in panels)))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels) + 2, height),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, (axis_label, columns) in zip(axes[0], panels):
        values = data[columns].set_axis(row_labels)
        errors = None
        if interval and len(columns) == 1:
            lower, upper = (data[column] for column in interval)
            center = data[columns[0]]
            errors = [(center - lower).clip(lower=0).to_numpy(),
                      (upper - center).clip(lower=0).to_numpy()]
        values.plot.barh(ax=ax, xlabel=axis_label, legend=len(columns) > 1,
                         xerr=errors, capsize=3 if errors is not None else 0)
        ax.axvline(0, color="0.35", linewidth=0.8)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0, 0].invert_yaxis()
    if title:
        fig.suptitle(title)
    plt.show()
