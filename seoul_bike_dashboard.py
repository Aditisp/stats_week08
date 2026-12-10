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

    return alt, mo, np, pd, sm, smf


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
    return


@app.cell
def _(df):
    # Check that the data loaded
    df.shape
    return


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
    return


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
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # What drives hourly rentals?

    - **Time of day.** Both models estimate about **87% fewer rentals at 04:00 than at 08:00**. At 18:00, Poisson estimates **14.5% more** rentals than at 08:00, while the negative binomial estimates **0.5% fewer**.
    - **Season and day type.** Both models estimate fewer rentals in winter than in spring (**55% fewer with Poisson, 42% fewer with the negative binomial**) and on holidays compared with regular weekdays (**18% and 23% fewer**, respectively).
    - **Weather.** Both models estimate more rentals as temperatures rise and fewer as rainfall increases. For each additional **1 mm of rain**, Poisson estimates **43% fewer** rentals and the negative binomial estimates **12% fewer**.

    Each comparison holds the other predictors fixed. The models agree on the direction of several effects, but the choice of model matters for how much of a drop planners expect in rain and whether 18:00 is busier than 08:00.
    """)
    return


@app.cell
def _():
    import altair as alt

    return (alt,)


@app.cell
def _(analysis_df, nb_fit, np, pd, poisson_fit):
    # Compare predictive uncertainty for a typical weekday in spring.
    # Weather values are set to the observed median values.
    _weather_reference = {
        "temperature": float(analysis_df["temperature"].median()),
        "humidity": float(analysis_df["humidity"].median()),
        "wind": float(analysis_df["wind"].median()),
        "rainfall": float(analysis_df["rainfall"].median()),
        "snowfall": float(analysis_df["snowfall"].median()),
    }

    _typical_hours = pd.DataFrame({
        "hour": np.arange(24),
        "season": "Spring",
        "day_type": "Weekday",
        **{key: [value] * 24 for key, value in _weather_reference.items()},
    })

    _poisson_means = np.asarray(poisson_fit.predict(_typical_hours), dtype=float)
    _nb_means = np.asarray(nb_fit.predict(_typical_hours), dtype=float)
    _alpha = float(nb_fit.model.family.alpha)

    _rng = np.random.default_rng(2026)
    _simulation_rows = []

    for _hour, _mu_p, _mu_nb in zip(
        _typical_hours["hour"], _poisson_means, _nb_means
    ):
        _poisson_draws = _rng.poisson(max(_mu_p, 0), size=10_000)

        # Statsmodels Negative Binomial GLM uses:
        # variance = mu + alpha * mu**2
        _nb_size = 1.0 / _alpha
        _nb_probability = _nb_size / (_nb_size + max(_mu_nb, 1e-10))
        _nb_draws = _rng.negative_binomial(
            _nb_size, _nb_probability, size=10_000
        )

        for _model_name, _mean, _draws in [
            ("Poisson", _mu_p, _poisson_draws),
            ("Negative binomial", _mu_nb, _nb_draws),
        ]:
            _simulation_rows.append({
                "hour": int(_hour),
                "Model": _model_name,
                "predicted_mean": float(_mean),
                "lower_5": float(np.percentile(_draws, 5)),
                "upper_95": float(np.percentile(_draws, 95)),
            })

    prediction_df = pd.DataFrame(_simulation_rows)
    prediction_df["interval_width"] = (
        prediction_df["upper_95"] - prediction_df["lower_5"]
    )
    prediction_df["hour_label"] = prediction_df["hour"].map(
        lambda value: f"{value:02d}:00"
    )

    # Pearson residuals show how far observed rentals are from fitted values,
    # scaled by the model's estimated standard deviation.
    _residual_data = analysis_df[
        ["rentals", "hour", "day_type", "season", "temperature", "rainfall"]
    ].copy()

    _mu_poisson = np.maximum(np.asarray(poisson_fit.fittedvalues), 1e-8)
    _mu_nb = np.maximum(np.asarray(nb_fit.fittedvalues), 1e-8)

    _residual_data["poisson_pearson"] = (
        _residual_data["rentals"].to_numpy() - _mu_poisson
    ) / np.sqrt(_mu_poisson)

    _residual_data["nb_pearson"] = (
        _residual_data["rentals"].to_numpy() - _mu_nb
    ) / np.sqrt(_mu_nb + _alpha * (_mu_nb ** 2))

    _residual_data["temperature_band"] = pd.cut(
        _residual_data["temperature"],
        bins=[-np.inf, 0, 10, 20, 30, np.inf],
        labels=["Below 0°C", "0–10°C", "10–20°C", "20–30°C", "Above 30°C"],
    ).astype(str)

    _residual_data["rainfall_band"] = np.where(
        _residual_data["rainfall"].eq(0), "No rain", "Rain"
    )

    _residual_rows = []
    _dimensions = [
        "hour", "day_type", "season", "temperature_band", "rainfall_band"
    ]

    for _dimension in _dimensions:
        _grouped = (
            _residual_data.groupby(_dimension, observed=True)
            .agg(
                n=("rentals", "size"),
                poisson_rmse_resid=(
                    "poisson_pearson",
                    lambda values: float(np.sqrt(np.mean(np.square(values)))),
                ),
                nb_rmse_resid=(
                    "nb_pearson",
                    lambda values: float(np.sqrt(np.mean(np.square(values)))),
                ),
            )
            .reset_index()
            .rename(columns={_dimension: "category"})
        )
        _grouped["dimension"] = _dimension
        _grouped["category"] = _grouped["category"].astype(str)
        _residual_rows.append(_grouped)

    residual_summary = pd.concat(_residual_rows, ignore_index=True)
    return prediction_df, residual_summary


@app.cell
def _(analysis_df, mo):
    # Scenario controls allow the user to explore different conditions.
    season_ui = mo.ui.dropdown(
        options=["Spring", "Summer", "Autumn", "Winter"],
        value="Spring",
        label="Season",
    )

    day_type_ui = mo.ui.dropdown(
        options=["Weekday", "Weekend", "Holiday"],
        value="Weekday",
        label="Day type",
    )

    temperature_ui = mo.ui.slider(
        start=-17.8, stop=39.4, step=0.5,
        value=float(analysis_df["temperature"].median()),
        label="Temperature (°C)",
    )

    humidity_ui = mo.ui.slider(
        start=0, stop=100, step=1,
        value=int(analysis_df["humidity"].median()),
        label="Humidity (%)",
    )

    wind_ui = mo.ui.slider(
        start=0, stop=7.5, step=0.1,
        value=float(analysis_df["wind"].median()),
        label="Wind speed (m/s)",
    )

    rainfall_ui = mo.ui.slider(
        start=0, stop=35, step=0.5,
        value=float(analysis_df["rainfall"].median()),
        label="Rainfall (mm)",
    )

    snowfall_ui = mo.ui.slider(
        start=0, stop=9, step=0.1,
        value=float(analysis_df["snowfall"].median()),
        label="Snowfall (cm)",
    )

    residual_dimension_ui = mo.ui.dropdown(
        options=[
            "hour", "day_type", "season",
            "temperature_band", "rainfall_band",
        ],
        value="hour",
        label="Group prediction errors by",
    )

    mo.vstack([
        mo.md("## Explore a demand scenario"),
        mo.hstack([season_ui, day_type_ui]),
        mo.hstack([temperature_ui, humidity_ui]),
        mo.hstack([wind_ui, rainfall_ui, snowfall_ui]),
        mo.md("## Explore where the models miss most"),
        residual_dimension_ui,
    ])
    return (
        day_type_ui,
        humidity_ui,
        rainfall_ui,
        residual_dimension_ui,
        season_ui,
        snowfall_ui,
        temperature_ui,
        wind_ui,
    )


@app.cell
def _(
    day_type_ui,
    humidity_ui,
    nb_fit,
    np,
    pd,
    poisson_fit,
    rainfall_ui,
    season_ui,
    snowfall_ui,
    temperature_ui,
    wind_ui,
):
    # Predict rentals for each hour under the selected conditions.
    scenario_df = pd.DataFrame({
        "hour": np.arange(24),
        "season": season_ui.value,
        "day_type": day_type_ui.value,
        "temperature": temperature_ui.value,
        "humidity": humidity_ui.value,
        "wind": wind_ui.value,
        "rainfall": rainfall_ui.value,
        "snowfall": snowfall_ui.value,
    })

    scenario_df["Poisson prediction"] = poisson_fit.predict(scenario_df)
    scenario_df["Negative binomial prediction"] = nb_fit.predict(scenario_df)

    scenario_long_df = scenario_df.melt(
        id_vars=["hour"],
        value_vars=["Poisson prediction", "Negative binomial prediction"],
        var_name="Model",
        value_name="Predicted rentals",
    )
    scenario_long_df["hour_label"] = scenario_long_df["hour"].map(
        lambda value: f"{value:02d}:00"
    )
    return scenario_df, scenario_long_df


@app.cell
def _(
    alt,
    mo,
    prediction_df,
    residual_dimension_ui,
    residual_summary,
    scenario_df,
    scenario_long_df,
):
    # Chart 1: scenario-based hourly demand from both models.
    _scenario_chart = (
        alt.Chart(scenario_long_df)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("hour:Q", title="Hour of day", axis=alt.Axis(tickMinStep=2)),
            y=alt.Y("Predicted rentals:Q", title="Predicted rentals"),
            color=alt.Color("Model:N", title="Model"),
            tooltip=[
                alt.Tooltip("hour_label:N", title="Hour"),
                alt.Tooltip("Model:N"),
                alt.Tooltip("Predicted rentals:Q", format=".1f"),
            ],
        )
        .properties(
            title="Predicted hourly rentals under selected conditions",
            height=300,
        )
    )

    # Chart 2: predictive 90% intervals for a typical spring weekday.
    _interval_chart_base = alt.Chart(prediction_df).encode(
        x=alt.X("hour:Q", title="Hour of day"),
        color=alt.Color("Model:N", title="Model"),
    )

    _interval_band = _interval_chart_base.mark_area(opacity=0.16).encode(
        y=alt.Y("lower_5:Q", title="Rental count"),
        y2="upper_95:Q",
        tooltip=[
            alt.Tooltip("hour_label:N", title="Hour"),
            alt.Tooltip("Model:N"),
            alt.Tooltip("lower_5:Q", title="5th percentile", format=".0f"),
            alt.Tooltip("upper_95:Q", title="95th percentile", format=".0f"),
        ],
    )

    _interval_line = _interval_chart_base.mark_line(
        point=True, strokeWidth=2
    ).encode(
        y="predicted_mean:Q",
        tooltip=[
            alt.Tooltip("hour_label:N", title="Hour"),
            alt.Tooltip("Model:N"),
            alt.Tooltip("predicted_mean:Q", title="Expected rentals", format=".1f"),
        ],
    )

    _interval_chart = (
        _interval_band + _interval_line
    ).properties(
        title="Prediction uncertainty: expected rentals and 90% intervals",
        height=320,
    )

    # Identify the three widest intervals for each model.
    _widest_intervals = (
        prediction_df.sort_values("interval_width", ascending=False)
        .groupby("Model", group_keys=False)
        .head(3)
        [["Model", "hour_label", "predicted_mean",
          "lower_5", "upper_95", "interval_width"]]
        .round(1)
    )

    # Chart 3: compare scaled prediction errors for the selected grouping.
    _selected_dimension = residual_dimension_ui.value
    _resid_subset = residual_summary[
        residual_summary["dimension"].eq(_selected_dimension)
    ].copy()

    _resid_long = _resid_subset.melt(
        id_vars=["category", "n"],
        value_vars=["poisson_rmse_resid", "nb_rmse_resid"],
        var_name="Model",
        value_name="RMSE of Pearson residuals",
    )

    _resid_long["Model"] = _resid_long["Model"].map({
        "poisson_rmse_resid": "Poisson",
        "nb_rmse_resid": "Negative binomial",
    })

    _residual_chart = (
        alt.Chart(_resid_long)
        .mark_bar()
        .encode(
            x=alt.X("category:N", title=_selected_dimension, sort=None),
            xOffset="Model:N",
            y=alt.Y(
                "RMSE of Pearson residuals:Q",
                title="RMSE of Pearson residuals",
            ),
            color=alt.Color("Model:N", title="Model"),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("Model:N"),
                alt.Tooltip("n:Q", title="Observations"),
                alt.Tooltip(
                    "RMSE of Pearson residuals:Q", format=".2f"
                ),
            ],
        )
        .properties(
            title=f"Where prediction errors are larger: {_selected_dimension}",
            height=300,
        )
    )

    mo.vstack([
        mo.md("# Group 8 · Seoul's shared bikes dashboard"),
        mo.md(
            "Explore how time, weather and season affect demand. "
            "Compare Poisson and Negative Binomial predictions."
        ),
        _scenario_chart,
        mo.ui.table(
            scenario_df.round(1),
            page_size=24,
            selection=None,
        ),
        _interval_chart,
        mo.md(
            "### Hours with the widest 90% prediction intervals\n"
            "A wider interval means greater uncertainty in the number "
            "of rentals predicted for that hour."
        ),
        mo.ui.table(
            _widest_intervals,
            page_size=6,
            selection=None,
        ),
        _residual_chart,
        mo.md(
            "### How to interpret the model comparison\n"
            "- Wider prediction intervals mean less certainty about the "
            "number of rentals in an individual hour.\n"
            "- Higher RMSE of Pearson residuals indicates larger scaled "
            "prediction errors in that group.\n"
            "- Compare both measures before deciding how many spare bikes "
            "to allocate. Do not choose a model from p-values alone."
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
