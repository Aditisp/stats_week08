# /// script
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "pingouin==0.7.0",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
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

    return mo, np, pd, sm, smf


@app.cell
def _(pd):
    ### Load the public copy of the UCI Seoul Bike Sharing dataset
    url = "https://raw.githubusercontent.com/Andy403/Seoul_bike_rental/main/SeoulBikeData.csv"
    df = pd.read_csv(url, encoding="latin-1")
    return (df,)


@app.cell
def _():
    # Display the group title and contributor names
    import marimo as _mo

    _mo.md("""
    # Group 8 · Seoul’s shared bikes Dashboard

    **Contributors:** Humphrey Chiranda, [Member 2 full name], [Member 3 full name]
    """)


@app.cell
def _(df):
    # Check that the data loaded
    df.shape


@app.cell
def _(df, mo):
    #Keep only hours when the bike-sharing system was operating
    model_df = df.loc[df["Functioning Day"].eq("Yes")].copy()

    mo.md(
        f"**Operating hours kept:** {len(model_df):,}  \n"
        f"**Closed hours excluded:** {len(df) - len(model_df):,}"
    )
    return (model_df,)


@app.cell
def _(model_df, np, pd):
    ###Prepare the same predictors for both count models
    analysis_df = model_df.rename(
        columns={
            "Rented Bike Count": "rentals",
            "Hour": "hour",
            "Temperature(°C)": "temperature",
            "Humidity(%)": "humidity",
            "Wind speed (m/s)": "wind",
            "Rainfall(mm)": "rainfall",
            "Snowfall (cm)": "snowfall",
            "Seasons": "season",
        }
    )

    analysis_df["date"] = pd.to_datetime(analysis_df["Date"], format="%d/%m/%Y")

    # Holiday takes priority over Weekend; everything else is a Weekday
    analysis_df["day_type"] = np.select(
        [
            analysis_df["Holiday"].eq("Holiday"),
            analysis_df["date"].dt.dayofweek.ge(5),
        ],
        ["Holiday", "Weekend"],
        default="Weekday",
    )

    # Temperature is used, dew point is left out on purpose (almost the same information)
    analysis_df = analysis_df[
        ["rentals", "hour", "temperature", "humidity", "wind",
         "rainfall", "snowfall", "season", "day_type"]
    ]
    return (analysis_df,)


@app.cell
def _(analysis_df):
    # Quick check, delete before the final dashboard
    analysis_df["day_type"].value_counts()


@app.cell
def _(analysis_df, mo, np, sm, smf):
    # Fit the Poisson and negative binomial models with the same predictors

    from scipy.optimize import minimize_scalar as _minimize_scalar

    bike_formula = (
        "rentals ~ C(hour, Treatment(reference=8))"
        " + C(season, Treatment(reference='Spring'))"
        " + C(day_type, Treatment(reference='Weekday'))"
        " + temperature + humidity + wind + rainfall + snowfall"
    )

    poisson_fit = smf.glm(
        formula=bike_formula,
        data=analysis_df,
        family=sm.families.Poisson(),
    ).fit()


    def _fit_nb(alpha):
        return smf.glm(
            formula=bike_formula,
            data=analysis_df,
            family=sm.families.NegativeBinomial(alpha=alpha),
        ).fit(start_params=poisson_fit.params.to_numpy())


    def _negative_log_likelihood(log_alpha):
        fit = _fit_nb(float(np.exp(log_alpha)))
        if not fit.converged or not np.isfinite(fit.llf):
            return np.inf
        return -fit.llf


    _log_alpha_bounds = (-10.0, 3.0)
    _alpha_search = _minimize_scalar(
        _negative_log_likelihood,
        bounds=_log_alpha_bounds,
        method="bounded",
    )

    if (
        not _alpha_search.success
        or not np.isfinite(_alpha_search.fun)
        or min(abs(_alpha_search.x - bound) for bound in _log_alpha_bounds) < 0.001
    ):
        raise RuntimeError("Could not find a reliable interior estimate for alpha.")

    nb_alpha = float(np.exp(_alpha_search.x))
    nb_fit = _fit_nb(nb_alpha)

    mo.md(
        f"**Operating hours used:** {int(poisson_fit.nobs):,}  \n"
        f"**Poisson converged:** {poisson_fit.converged}  \n"
        f"**Negative binomial converged:** {nb_fit.converged}  \n"
        f"**Estimated α:** {nb_alpha:.4f}"
    )
    return nb_fit, poisson_fit


@app.cell
def _(mo, nb_fit, np, pd, poisson_fit):
    #Convert model coefficients to rental multipliers and percentage changes

    _weather_labels = {
        "temperature": "Temperature · per 1°C warmer",
        "humidity": "Humidity · per 1 percentage point higher",
        "wind": "Wind speed · per 1 m/s faster",
        "rainfall": "Rainfall · per 1 mm more",
        "snowfall": "Snowfall · per 1 cm more",
    }


    def _effect_label(term):
        if term in _weather_labels:
            return _weather_labels[term]

        level = term.split("[T.", 1)[1].rstrip("]")
        if term.startswith("C(hour,"):
            return f"{int(level):02d}:00 vs 08:00"
        if term.startswith("C(season,"):
            return f"{level} vs Spring"
        return f"{level} vs regular weekday"


    _coef = pd.DataFrame(
        {
            "Poisson": poisson_fit.params,
            "Negative binomial": nb_fit.params,
        }
    ).drop(index="Intercept")

    effects_df = pd.DataFrame(
        {
            "Comparison": [_effect_label(term) for term in _coef.index],
            "Poisson multiplier": np.exp(_coef["Poisson"]),
            "Poisson change (%)": 100 * np.expm1(_coef["Poisson"]),
            "Negative binomial multiplier": np.exp(_coef["Negative binomial"]),
            "Negative binomial change (%)": 100 * np.expm1(_coef["Negative binomial"]),
        },
        index=_coef.index,
    ).reset_index(drop=True)

    mo.ui.table(effects_df.round(2), page_size=10, selection=None)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # What drives hourly rentals?

    - **Time of day.** Both models estimate about **87% fewer rentals at 04:00 than at 08:00**. At 18:00, Poisson estimates **14.5% more** rentals than at 08:00, while the negative binomial estimates **0.5% fewer**.
    - **Season and day type.** Both models estimate fewer rentals in winter than in spring (**55% fewer with Poisson, 42% fewer with the negative binomial**) and on holidays compared with regular weekdays (**18% and 23% fewer**, respectively).
    - **Weather.** Both models estimate more rentals as temperatures rise and fewer as rainfall increases. For each additional **1 mm of rain**, Poisson estimates **43% fewer** rentals and the negative binomial estimates **12% fewer**.

    Each comparison holds the other predictors fixed. The models agree on the direction of several effects, but the choice of model matters for how much of a drop planners expect in rain and whether 18:00 is busier than 08:00.
    """)


if __name__ == "__main__":
    app.run()
