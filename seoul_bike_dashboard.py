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

    return alt, mo, np, pd, sm, smf


@app.cell
def _(pd):
    url = "https://archive.ics.uci.edu/static/public/560/data.csv"

    df = pd.read_csv(url)
    return (df,)


@app.cell
def _(df, pd):
    ## Preparing the shared modelling data and audit the operating hours
    _columns = {
        "Date": "date",
        "Rented Bike Count": "rentals",
        "Hour": "hour",
        "Temperature": "temperature_c",
        "Humidity": "humidity_pct",
        "Rainfall": "rain_mm",
        "Seasons": "season",
        "Holiday": "holiday",
        "Functioning Day": "functioning",
    }

    _data = df[list(_columns)].rename(columns=_columns).copy()
    _data["date"] = pd.to_datetime(_data["date"], format="%d/%m/%Y")
    _data = _data.sort_values(["date", "hour"]).reset_index(drop=True)

    assert _data.notna().all().all(), "A required field has a missing value."
    assert not _data.duplicated(["date", "hour"]).any(), "More than one row per hour."
    assert _data["hour"].isin(range(24)).all(), "Invalid hour."
    assert _data["rentals"].ge(0).all() and _data["rentals"].mod(1).eq(0).all()
    assert _data["functioning"].isin(["Yes", "No"]).all()
    assert _data["holiday"].isin(["Holiday", "No Holiday"]).all()

    _operating = _data["functioning"].eq("Yes")
    bike_hours = _data.loc[_operating].drop(columns="functioning").copy()

    _day_type = pd.Series("Weekday", index=bike_hours.index)
    _day_type.loc[bike_hours["date"].dt.day_of_week.ge(5)] = "Weekend"
    _day_type.loc[bike_hours["holiday"].eq("Holiday")] = "Public holiday"
    bike_hours["day_type"] = pd.Categorical(
        _day_type, categories=["Weekday", "Weekend", "Public holiday"]
    )
    bike_hours["humidity_10pp"] = bike_hours["humidity_pct"] / 10

    bike_audit = pd.DataFrame({
        "Check": [
            "Source hours",
            "Non-functioning hours excluded",
            "Operating hours retained",
            "Operating hours with zero rentals",
        ],
        "Hours": [
            len(_data),
            int((~_operating).sum()),
            len(bike_hours),
            int(bike_hours["rentals"].eq(0).sum()),
        ],
    })

    bike_audit
    return (bike_hours,)


@app.cell
def _(bike_hours, np):
    # Encode repeating time patterns and add separate Sunday and holiday flags
    _dow = bike_hours["date"].dt.day_of_week
    _month = bike_hours["date"].dt.month

    _hour_angle = 2 * np.pi * bike_hours["hour"] / 24
    _dow_angle = 2 * np.pi * _dow / 7
    _month_angle = 2 * np.pi * (_month - 1) / 12

    bike_model_data = bike_hours.assign(
        hour_sin=np.sin(_hour_angle),
        hour_cos=np.cos(_hour_angle),
        dow_sin=np.sin(_dow_angle),
        dow_cos=np.cos(_dow_angle),
        month_sin=np.sin(_month_angle),
        month_cos=np.cos(_month_angle),
        is_sunday=_dow.eq(6).astype(int),
        is_holiday=bike_hours["holiday"].eq("Holiday").astype(int),
    )

    bike_model_data.groupby(["is_sunday", "is_holiday"]).size().rename("Hours").reset_index()
    return (bike_model_data,)


@app.cell
def _(alt, bike_model_data, np):
    ## Comparing observed hourly rental profiles across four day types
    _day_order = ["Weekday", "Saturday", "Sunday", "Public holiday"]

    _profile_group = np.select(
        [
            bike_model_data["is_holiday"].eq(1),
            bike_model_data["is_sunday"].eq(1),
            bike_model_data["date"].dt.day_of_week.eq(5),
        ],
        ["Public holiday", "Sunday", "Saturday"],
        default="Weekday",
    )

    hour_profile = (
        bike_model_data.assign(profile_group=_profile_group)
        .groupby(["profile_group", "hour"], observed=True)["rentals"]
        .agg(mean_rentals="mean", observed_hours="size")
        .reset_index()
    )

    assert hour_profile["observed_hours"].sum() == len(bike_model_data)

    rental_profile_chart = (
        alt.Chart(hour_profile)
        .mark_line(point=True)
        .encode(
            x=alt.X("hour:Q", title="Hour of day",
                    axis=alt.Axis(values=[0, 4, 8, 12, 16, 20, 23])),
            y=alt.Y("mean_rentals:Q", title="Average observed rentals"),
            color=alt.Color("profile_group:N", title="Day type", sort=_day_order),
            tooltip=[
                alt.Tooltip("profile_group:N", title="Day type"),
                alt.Tooltip("hour:Q", title="Hour"),
                alt.Tooltip("mean_rentals:Q", title="Mean rentals", format=".0f"),
                alt.Tooltip("observed_hours:Q", title="Observations"),
            ],
        )
        .properties(title="When Seoul rents bikes", width="container")
    )

    rental_profile_chart


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Part 1 · Data and observed rental patterns is ended

    - Kept 8,465 operating hours and excluded 295 shutdown hours.
    - Encoded hour, day of week, and month with sine and cosine. Sunday and public holidays have separate flags.
    - Weekday rentals peak at 08:00 and 18:00. Saturdays and Sundays have a broader late-afternoon peak.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Part 2 · Validation setup

    - Split all 8,465 operating hours into five folds, keeping each calendar week intact.
    - Every fold includes Sundays and public holidays. Both model families will use the same held-out weeks.
    - Next: test whether a second daily sine/cosine pair improves predictions around the morning and evening peaks.
    """)


@app.cell
def _(bike_model_data, pd):
    ## Creating five validation folds while keeping each calendar week intact
    _week_start = (
        bike_model_data["date"]
        - pd.to_timedelta(bike_model_data["date"].dt.day_of_week, unit="D")
    )
    _week_number = (_week_start - _week_start.min()).dt.days // 7

    bike_cv_data = bike_model_data.assign(
        week_start=_week_start,
        validation_fold=(_week_number % 5 + 1).astype(int),
    )

    fold_summary = (
        bike_cv_data.groupby("validation_fold")
        .agg(
            weeks=("week_start", "nunique"),
            operating_hours=("rentals", "size"),
            sunday_hours=("is_sunday", "sum"),
            holiday_hours=("is_holiday", "sum"),
        )
        .reset_index()
    )

    assert len(fold_summary) == 5
    assert fold_summary["operating_hours"].sum() == 8_465

    fold_summary
    return (bike_cv_data,)


@app.cell
def _(bike_cv_data, np, pd, sm, smf):
    ## Comparing one and two daily harmonics on the same held-out weeks
    _angle = 4 * np.pi * bike_cv_data["hour"] / 24

    bike_fit_data = bike_cv_data.assign(
        hour_sin2=np.sin(_angle),
        hour_cos2=np.cos(_angle),
    )

    _base_formula = (
        "rentals ~ hour_sin + hour_cos + dow_sin + dow_cos"
        " + month_sin + month_cos + is_sunday + is_holiday"
        " + temperature_c + humidity_10pp + rain_mm"
    )

    daily_cycle_formulas = {
        "One daily harmonic": _base_formula,
        "Two daily harmonics": _base_formula + " + hour_sin2 + hour_cos2",
    }

    _errors = []

    for _fold in sorted(bike_fit_data["validation_fold"].unique()):
        _held_out = bike_fit_data["validation_fold"].eq(_fold)
        _train = bike_fit_data.loc[~_held_out]
        _test = bike_fit_data.loc[_held_out]

        _peak = (
            _test["hour"].isin([8, 18])
            & _test["date"].dt.day_of_week.lt(5)
            & _test["is_holiday"].eq(0)
        )

        for _label, _formula in daily_cycle_formulas.items():
            _fit = smf.glm(_formula, data=_train, family=sm.families.Poisson()).fit()
            _error = (_test["rentals"] - _fit.predict(_test)).abs()
            _errors.append(pd.DataFrame({
                "Specification": _label,
                "Absolute error": _error,
                "Peak absolute error": _error.where(_peak),
            }))

    daily_cycle_comparison = (
        pd.concat(_errors, ignore_index=True)
        .groupby("Specification", sort=False)
        .agg(
            overall_mae=("Absolute error", "mean"),
            weekday_peak_mae=("Peak absolute error", "mean"),
        )
        .round(1)
        .reset_index()
    )

    daily_cycle_comparison
    return bike_fit_data, daily_cycle_formulas


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why we kept two daily harmonics

    - **What we saw.** Weekday rentals peaked around 08:00 and 18:00. A single 24-hour sine/cosine pair gives the hour-of-day effect one peak when other predictors are held fixed. Adding a 12-hour pair lets it represent two.
    - **How we tested it.** Both Poisson models used the same weather and calendar predictors and predicted the same five sets of held-out weeks. The second sine/cosine pair was the only change.
    - **What improved.** Overall mean absolute error fell from **311.7 to 279.4 rentals per hour (10.4%)**. At 08:00 and 18:00 on non-holiday weekdays, it fell from **811.5 to 697.3 rentals per hour (14.1%)**.
    - **What we chose.** We kept both harmonics for the Poisson and Negative Binomial models. Errors at those peak hours remained substantial even after the improvement.
    """)


@app.cell
def _(bike_fit_data, daily_cycle_formulas, np, pd, sm, smf):
    bike_formula = daily_cycle_formulas["Two daily harmonics"]

    poisson_fit = smf.glm(
        bike_formula,
        data=bike_fit_data,
        family=sm.families.Poisson(),
    ).fit()

    # Use the Poisson fit to initialize the Negative Binomial regression dispersion estimate
    _mu = poisson_fit.fittedvalues
    _squared_error = (bike_fit_data.loc[_mu.index, "rentals"] - _mu) ** 2
    _alpha_start = max(0.01, float((_squared_error - _mu).sum() / (_mu**2).sum()))

    _nb_mle = smf.negativebinomial(
        bike_formula,
        data=bike_fit_data,
        loglike_method="nb2",
    ).fit(
        start_params=np.r_[poisson_fit.params.to_numpy(), _alpha_start],
        method="bfgs",
        maxiter=300,
        disp=False,
    )

    nb_alpha = float(_nb_mle.params["alpha"])
    assert _nb_mle.mle_retvals["converged"] and np.isfinite(nb_alpha) and nb_alpha > 0

    nb_fit = smf.glm(
        bike_formula,
        data=bike_fit_data,
        family=sm.families.NegativeBinomial(alpha=nb_alpha),
    ).fit(start_params=_nb_mle.params.drop("alpha").to_numpy())

    pd.DataFrame({
        "Model": ["Poisson", "Negative Binomial"],
        "Operating hours": [int(poisson_fit.nobs), int(nb_fit.nobs)],
        "Converged": [poisson_fit.converged, nb_fit.converged],
        "Estimated alpha": [None, round(nb_alpha, 3)],
    })
    return bike_formula, nb_alpha, nb_fit, poisson_fit


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why estimate alpha?

    - **Poisson** assumes that hourly rental counts have a variance equal to their expected count, given the predictors.
    - **Negative Binomial (NB2)** adds an extra variance term, $\alpha\mu^2$, where $\mu$ is the expected hourly count. This lets variation grow faster as expected rentals increase.
    - **What we estimated.** Both models used the same predictors and **8,465 operating hours**. The full-data NB2 fit estimated **$\alpha = 0.383$**. We re-estimated alpha using the training weeks in each validation fold.
    """)


@app.cell
def _(bike_fit_data, bike_formula, np, pd, sm, smf):
    ##
    _oof_rows = []

    for _fold in sorted(bike_fit_data["validation_fold"].unique()):
        _held_out = bike_fit_data["validation_fold"].eq(_fold)
        _train = bike_fit_data.loc[~_held_out]
        _test = bike_fit_data.loc[_held_out]

        _poisson = smf.glm(
            bike_formula, data=_train, family=sm.families.Poisson()
        ).fit()

        _mu = _poisson.fittedvalues
        _squared_error = (_train.loc[_mu.index, "rentals"] - _mu) ** 2
        _alpha_start = max(0.01, float((_squared_error - _mu).sum() / (_mu**2).sum()))

        _nb_mle = smf.negativebinomial(
            bike_formula, data=_train, loglike_method="nb2"
        ).fit(
            start_params=np.r_[_poisson.params.to_numpy(), _alpha_start],
            method="bfgs",
            maxiter=300,
            disp=False,
        )

        _alpha = float(_nb_mle.params["alpha"])
        assert _nb_mle.mle_retvals["converged"] and np.isfinite(_alpha) and _alpha > 0

        _nb = smf.glm(
            bike_formula, data=_train, family=sm.families.NegativeBinomial(alpha=_alpha)
        ).fit(start_params=_nb_mle.params.drop("alpha").to_numpy())

        assert _poisson.converged and _nb.converged, f"Fit failed in fold {_fold}"

        for _label, _model, _dispersion in [
            ("Poisson", _poisson, 0.0),
            ("Negative Binomial", _nb, _alpha),
        ]:
            _predicted = _model.predict(_test)
            _oof_rows.append(
                _test[["validation_fold", "hour", "rentals", "rain_mm", "is_sunday", "is_holiday"]]
                .assign(
                    model=_label,
                    predicted=_predicted,
                    residual=_test["rentals"] - _predicted,
                    alpha=_dispersion,
                )
            )

    bike_oof_predictions = pd.concat(_oof_rows, ignore_index=True)

    bike_cv_comparison = (
        bike_oof_predictions.groupby("model", sort=False)
        .agg(
            hours=("residual", "size"),
            MAE=("residual", lambda errors: errors.abs().mean()),
            RMSE=("residual", lambda errors: np.sqrt(errors.pow(2).mean())),
        )
        .round(1)
        .reset_index()
    )

    bike_cv_comparison
    return (bike_oof_predictions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Which model predicts the hourly count more closely?

    - **How to read the table.** MAE is the average size of the prediction error in rentals. RMSE is also measured in rentals and gives larger misses more weight.
    - **What we found.** Poisson had lower error on both measures across the held-out weeks. Its **MAE was 279.4 vs 304.9**, and its **RMSE was 396.7 vs 471.6**, compared with Negative Binomial.
    - **What this comparison tells us.** We reused the same five folds to choose the daily harmonics. These scores describe how the selected models predicted hourly counts in those folds. For spare-bike planning, we also need to check how often each model’s prediction range contains the observed count.
    """)


@app.cell
def _(alt, bike_oof_predictions):
    ##
    bike_hourly_errors = (
        bike_oof_predictions
        .assign(absolute_error=lambda rows: rows["residual"].abs())
        .groupby(["model", "hour"], as_index=False)
        .agg(
            mae=("absolute_error", "mean"),
            operating_hours=("absolute_error", "size"),
        )
    )

    bike_hourly_error_chart = (
        alt.Chart(bike_hourly_errors)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "hour:Q",
                title="Hour of day (Seoul time)",
                axis=alt.Axis(values=[0, 4, 8, 12, 16, 20, 23]),
            ),
            y=alt.Y("mae:Q", title="Mean absolute error (rentals)"),
            color=alt.Color("model:N", title="Model"),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("hour:Q", title="Hour"),
                alt.Tooltip("mae:Q", title="Mean absolute error", format=".1f"),
                alt.Tooltip("operating_hours:Q", title="Operating hours"),
            ],
        )
        .properties(title="When do the models miss by the most?", width="container")
    )

    bike_hourly_error_chart


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### When do the models miss by the most?

    - **08:00 · Morning peak.** Poisson’s mean absolute error was **576 rentals**, and Negative Binomial’s was **586**.
    - **18:00 · Evening peak.** Poisson’s mean absolute error was **559 rentals**, and Negative Binomial’s was **611**.
    - **How to read these peaks.** The chart pools all operating days, including weekends and holidays. Poisson’s largest average miss was at 08:00, and Negative Binomial’s was at 18:00.
    - **What matters for planning.** Both hours deserve attention. To see whether a model tends to underestimate rentals at either peak, we need to check whether observed counts tend to exceed its predictions.
    """)


@app.cell
def _(bike_oof_predictions):
    bike_peak_bias = (
        bike_oof_predictions.loc[bike_oof_predictions["hour"].isin([8, 18])]
        .groupby(["hour", "model"], as_index=False)
        .agg(
            mean_shortfall=("residual", "mean"),
            underpredicted_pct=("residual", lambda errors: 100 * errors.gt(0).mean()),
        )
        .round(1)
    )

    bike_peak_bias


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Do the models underestimate rentals at peak hours?

    - **How to read the table.** A positive residual means more bikes were rented than predicted. `mean_shortfall` averages the signed errors across all held-out observations at that hour. `underpredicted_pct` shows how often the model predicted too few rentals.
    - **08:00.** Poisson underestimated rentals in **68.3%** of observations, with an average shortfall of **447.4 rentals**. Negative Binomial underestimated in **67.7%**, with an average shortfall of **432.7 rentals**.
    - **18:00.** Poisson underestimated in **57.2%** of observations, with an average shortfall of **258.9 rentals**. Negative Binomial underestimated in **63.5%**, with an average shortfall of **273.7 rentals**.
    - **Planning implication.** Both models tended to underestimate rentals at both peaks, with a larger average shortfall at **08:00**. For spare-bike planning, the next check is how often each model’s upper prediction limit was still below the observed rental count.
    """)


@app.cell
def _(bike_oof_predictions, pd):
    ##
    from scipy.stats import nbinom as _nbinom, poisson as _poisson_dist
    _mu = bike_oof_predictions["predicted"].to_numpy()
    _is_nb = bike_oof_predictions["model"].eq("Negative Binomial").to_numpy()
    _alpha = bike_oof_predictions.loc[_is_nb, "alpha"].to_numpy()

    _lower = _poisson_dist.ppf(0.05, _mu)
    _upper = _poisson_dist.ppf(0.95, _mu)

    _nb_size = 1 / _alpha
    _nb_prob = 1 / (1 + _alpha * _mu[_is_nb])
    _lower[_is_nb] = _nbinom.ppf(0.05, _nb_size, _nb_prob)
    _upper[_is_nb] = _nbinom.ppf(0.95, _nb_size, _nb_prob)

    bike_prediction_ranges = bike_oof_predictions.assign(
        lower_90=_lower,
        upper_90=_upper,
        width=_upper - _lower,
        covered=bike_oof_predictions["rentals"].between(_lower, _upper),
        above_range=bike_oof_predictions["rentals"].gt(_upper),
    )

    _peak_hours = bike_prediction_ranges.loc[
        bike_prediction_ranges["hour"].isin([8, 18])
    ].assign(period=lambda rows: rows["hour"].map({8: "08:00", 18: "18:00"}))

    bike_range_comparison = (
        pd.concat(
            [bike_prediction_ranges.assign(period="All operating hours"), _peak_hours],
            ignore_index=True,
        )
        .groupby(["period", "model"], sort=False)
        .agg(
            mean_width=("width", "mean"),
            coverage_pct=("covered", lambda values: 100 * values.mean()),
            above_range_pct=("above_range", lambda values: 100 * values.mean()),
        )
        .round(1)
        .reset_index()
    )

    bike_range_comparison
    return (bike_prediction_ranges,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How reliable are the 90% prediction ranges?

    - **How to read the table.** Coverage is the share of held-out rental counts inside the predicted range. The above-range percentage shows how often actual rentals exceeded the upper limit.
    - **Across all operating hours.** Poisson had lower point-prediction error, but its narrow ranges covered only **9.6%** of observed counts. Negative Binomial’s wider ranges covered **90.3%**, close to the 90% target.
    - **At the peaks.** Negative Binomial covered **89.2%** of counts at 18:00 and **58.4%** at 08:00. At 08:00, observed rentals exceeded even its upper limit **37.7%** of the time.
    - **For spare-bike planning.** Negative Binomial gives a better starting point for estimating uncertainty. The morning peak needs a separate check because the overall coverage figure hides how often the model’s upper limit falls short at 08:00.
    """)


@app.cell
def _(alt, bike_fit_data, nb_alpha, nb_fit, pd, poisson_fit):
    ##
    from scipy.stats import nbinom as _nbinom, poisson as _poisson_dist

    _dates = bike_fit_data["date"].dt
    _candidates = bike_fit_data.loc[
        bike_fit_data["hour"].eq(8)
        & _dates.day_of_week.lt(5)
        & _dates.month.isin([3, 4, 5])
        & bike_fit_data["is_holiday"].eq(0)
        & bike_fit_data["rain_mm"].eq(0)
    ].sort_values("date")
    _example = _candidates.iloc[[len(_candidates) // 2]]

    _poisson_mean = float(poisson_fit.predict(_example).iloc[0])
    _nb_mean = float(nb_fit.predict(_example).iloc[0])

    _poisson_range = _poisson_dist.ppf([0.05, 0.95], _poisson_mean)
    _nb_range = _nbinom.ppf(
        [0.05, 0.95], 1 / nb_alpha, 1 / (1 + nb_alpha * _nb_mean)
    )

    bike_example_ranges = pd.DataFrame({
        "model": ["Poisson", "Negative Binomial"],
        "expected": [_poisson_mean, _nb_mean],
        "lower": [int(_poisson_range[0]), int(_nb_range[0])],
        "upper": [int(_poisson_range[1]), int(_nb_range[1])],
    })

    _base = alt.Chart(bike_example_ranges).encode(
        y=alt.Y("model:N", title=None, sort=["Poisson", "Negative Binomial"]),
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("expected:Q", title="Expected rentals", format=".0f"),
            alt.Tooltip("lower:Q", title="5th percentile"),
            alt.Tooltip("upper:Q", title="95th percentile"),
        ],
    )
    _range = _base.mark_rule(strokeWidth=6, color="#4c78a8").encode(
        x=alt.X("lower:Q", title="Rentals in one hour", scale=alt.Scale(zero=True)),
        x2="upper:Q",
    )
    _mean = _base.mark_point(filled=True, size=110, color="#14283f").encode(
        x="expected:Q"
    )

    _row = _example.iloc[0]
    bike_example_range_chart = (_range + _mean).properties(
        width="container",
        height=115,
        title=alt.TitleParams(
            "How many rentals could Seoul see at 08:00?",
            subtitle=f"{_row['date']:%d %b %Y} · Dry weekday · {_row['temperature_c']:.1f} °C",
        ),
    )

    bike_example_range_chart


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What does uncertainty look like for one morning hour?

    - **Same conditions.** Both models use the weather and calendar conditions observed at **08:00 on 16 April 2018**, a dry weekday at **6.9 °C**.
    - **How to read the chart.** Each dot shows the expected rental count. Each bar spans the middle 90% of the counts predicted by that model.
    - **Poisson** expects about **551 rentals**, with a range of **513–590**. **Negative Binomial** expects about **456 rentals**, with a much wider range of **108–999**.
    - **Why it matters.** A model can predict a lower average and still allow for a much busier hour. This example shows how the model choice changes the range. The held-out results above show how often those ranges actually covered observed rentals.
    """)


@app.cell
def _(bike_fit_data, nb_fit, np, pd, poisson_fit):
    ##
    def _cycle_change(levels, terms, reference, comparison):
        _features = bike_fit_data.groupby(levels)[terms].first()
        return (_features.loc[comparison] - _features.loc[reference]).to_dict()


    _effect_changes = {
        "Temperature: +1 °C": {"temperature_c": 1},
        "Relative humidity: +10 percentage points": {"humidity_10pp": 1},
        "Rainfall: +1 mm": {"rain_mm": 1},
        "Public holiday vs non-holiday": {"is_holiday": 1},
        "Sunday vs Monday": _cycle_change(
            bike_fit_data["date"].dt.day_of_week,
            ["dow_sin", "dow_cos", "is_sunday"],
            0,
            6,
        ),
        "08:00 vs 05:00": _cycle_change(
            bike_fit_data["hour"],
            ["hour_sin", "hour_cos", "hour_sin2", "hour_cos2"],
            5,
            8,
        ),
        "April vs January": _cycle_change(
            bike_fit_data["date"].dt.month,
            ["month_sin", "month_cos"],
            1,
            4,
        ),
    }

    _effect_rows = []
    for _label, _changes in _effect_changes.items():
        _contrast = pd.Series(_changes, dtype=float)
        _poisson_change = _contrast.dot(poisson_fit.params.loc[_contrast.index])
        _nb_change = _contrast.dot(nb_fit.params.loc[_contrast.index])
        _effect_rows.append({
            "Comparison": _label,
            "Poisson change (%)": 100 * np.expm1(_poisson_change),
            "Negative Binomial change (%)": 100 * np.expm1(_nb_change),
        })

    bike_effect_comparison = pd.DataFrame(_effect_rows).round(1)

    bike_effect_comparison


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What changes expected hourly rentals?

    - **How to read the table.** Each percentage compares two conditions while holding the other predictors fixed. These are model estimates of how expected rentals differ.
    - **Where the models agree.** Both estimate about **13% fewer rentals on Sunday than on Monday**. Both also expect a substantial increase from **05:00 to 08:00**, estimated at **80.4%** by Poisson and **103.5%** by Negative Binomial.
    - **Where model choice matters most.** For **1 mm more rain**, Poisson estimates **43.7% fewer rentals**, and Negative Binomial estimates **11.8% fewer**. For **April versus January**, the estimated increases are **41.3%** and **13.2%**, respectively, at the same weather, hour, and day-type settings.
    - **Takeaway.** The models agree on the direction of all seven comparisons. The size of the rain and seasonal estimates depends substantially on which model we use.
    """)


@app.cell
def _(alt, bike_prediction_ranges, pd):
    ##
    bike_hourly_exceedance = (
        bike_prediction_ranges.loc[
            bike_prediction_ranges["model"].eq("Negative Binomial")
        ]
        .groupby("hour", as_index=False)
        .agg(exceedance_rate=("above_range", "mean"))
    )

    _bars = (
        alt.Chart(bike_hourly_exceedance)
        .mark_bar(color="#4c78a8")
        .encode(
            x=alt.X("hour:O", title="Hour of day (Seoul time)"),
            y=alt.Y(
                "exceedance_rate:Q",
                title="Hours above the upper limit",
                axis=alt.Axis(format=".0%"),
            ),
            tooltip=[
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("exceedance_rate:Q", title="Above the limit", format=".1%"),
            ],
        )
    )

    _reference = (
        alt.Chart(pd.DataFrame({"rate": [0.05]}))
        .mark_rule(color="#555555", strokeDash=[5, 4])
        .encode(y="rate:Q")
    )

    bike_exceedance_chart = (_bars + _reference).properties(
        width="container",
        height=230,
        title=alt.TitleParams(
            "When do rentals exceed the Negative Binomial upper limit?",
            subtitle="Held-out weeks · Dashed line marks the nominal 5% exceedance rate",
        ),
    )

    bike_exceedance_chart


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### When does the upper prediction limit fall short?

    - The dashed line marks the **5% benchmark**. Across all operating hours, rentals exceeded the Negative Binomial upper limit **4.4%** of the time.
    - The daily average hides a morning problem. Rentals exceeded the limit **22.1%** of the time at **07:00** and **37.7%** at **08:00**.
    - **Planning takeaway.** Check spare-bike needs separately at 07:00 and 08:00 rather than relying on how well the model performs overall.
    """)


if __name__ == "__main__":
    app.run()
