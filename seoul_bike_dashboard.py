import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    return alt, mo, np, pd, pg, sm, smf


@app.cell
def _(pd):
    url = "PASTE_THE_CSV_LINK_HERE"

    df = pd.read_csv(url)
    return (df,)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
