# Week 08 · Seoul's shared bikes: what drives demand, and how sure can we be?

In class, we modelled counts with generalized linear models: a **Poisson** GLM. In the coding drill, you ran a **negative binomial** GLM for counts with more spread than a Poisson allows. This week, your group works as **junior analysts for Seoul's transport department**, builds a **dashboard** with **both models** and **deploys it online**.

## The brief

Seoul runs a public bike-sharing system. Every day, the transport department decides how many bikes to keep at the stations and how many **spare bikes** to move around the city. Too few bikes and people walk away; too many and the bikes stand around unused.

The department asks three things:

1. **What drives hourly demand, and by how much?** Which conditions (time of day, weather, season, type of day) raise or lower the number of rentals, and by how many percent?
2. **When is demand hardest to predict?** In which hours or conditions can the department be least sure about the number of rentals? This decides how many spare bikes they need.
3. **Does the choice of model matter for planning?** Compare the **Poisson** and the **negative binomial** model: do they tell a different story about the effects, and about the uncertainty?

Your audience are transport planners, not statisticians. They need **plain words**, **a few clear numbers** and an **honest verdict*. Your verdict must come from your models, not from what you expect to find.

The dashboard must be **concise, to the point and easy to use**: someone who opens the link for the first time should understand it in a minute.

## The data

Source: [UCI Machine Learning Repository, Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand).

### General considerations

- Build a **concise** dashboard that answers the three questions of the brief with your **Poisson** and **negative binomial** models. Choose the predictors, charts and UI elements that make your answer clear, and leave out everything else.
- **Group number and members.** The title shows your **group number**, and the dashboard shows the **full names of the members who contributed**.
- **Deployed and tested.** The dashboard runs online and the link works (see *Deployment*).
- **Multipliers.** A count model works on the log scale, so read each coefficient as a **multiplier**, `np.exp(coef)`, or as a **change in percent**, `(np.exp(coef) - 1) * 100`. For example, 0.03 for `Temperature` means about **3 % more rentals per extra degree**, for an hour that is otherwise the same. Say what each effect is **per**: per degree, per mm of rain, compared to which reference category.
- **Dummies.** `pd.get_dummies(..., drop_first=True, dtype=int)` or `C(...)` in a formula. The dropped category is the **reference**: say what each coefficient is compared with.
- **Hardest to predict.** In the negative binomial, the spread grows with the expected count (`variance = λ + α·λ²`), so busy hours are always more uncertain in number of bikes. Go one step further: look at **where your model misses the most**, for example the Pearson residuals by hour of the day, by weather or by type of day. Which conditions does the model explain worst?
- **Poisson vs negative binomial.** Fit **the same predictors** with both families. Compare them on what matters for the department:
  - Do the **multipliers** change?
  - How **wide is the range of plausible counts** for a typical hour? For example, the middle 90 % of the counts each model expects for a weekday at 8:00 in spring. A quick way: simulate many hours with the predicted λ (and α for the negative binomial) and take the 5th and 95th percentiles:
    ```python
    rng = np.random.default_rng(1)
    poisson_draws = rng.poisson(lam, size=10_000)
    nb_draws = rng.negative_binomial(n=1 / alpha, p=1 / (1 + alpha * lam), size=10_000)
    np.percentile(nb_draws, [5, 95])
    ```
  - Which model would you use to plan spare bikes, and why?
- **p-values.** With about 8,000 hours almost everything is significant. Report the **size** of the effects, not only their significance.

### Watch out

- **Non-functioning hours.** When `Functioning Day` is `No`, the system was switched off and the count is 0 because nobody *could* rent a bike. Drop these hours before modelling.
- **Temperature and dew point.** They carry almost the same information. Do not put both in a model: keep one.
- **α must be estimated.** `sm.families.NegativeBinomial()` uses α = 1 unless you give it a value. Estimate α first, as in drill 8.
- **Rentals are not demand.** When a station is empty, nobody can rent a bike there, even if people want one. The data counts rentals, so in busy hours the real demand may be **higher** than the count. Say this in your verdict.
- **One year, one city, no stations.** The data covers one winter and one summer, and only the city total per hour. It **cannot tell** which stations need more bikes, or whether the patterns repeat in other years.

## Deployment

Deploy the dashboard as a static website with **GitHub Pages**. Use **Netlify** or **molab** only if GitHub Pages does not work. GitLab is only for your submission, not for hosting.

**Before you start:** connect your local git with your GitHub account, following the instructions from **week 1**.

1. Create a new folder for the app, outside the GitLab repository, and turn it into a git repository:
   ```bash
   mkdir app-repo
   cd app-repo
   git init
   ```
2. Copy your `seoul_bike_dashboard.py` into that folder.
3. Open it in a sandbox and **wait until it runs as expected**. Install the libraries it asks for:
   ```bash
   uvx marimo edit --sandbox seoul_bike_dashboard.py
   ```
4. Close the notebook.
5. Export it as a WebAssembly app into a `docs` folder:
   ```bash
   mkdir docs
   uvx marimo export html-wasm seoul_bike_dashboard.py -o docs
   ```
6. Create a `.gitignore`, check with `git status` what would be uploaded, and add everything that should not be published (for example `.venv/`, `__pycache__/`):
   ```bash
   touch .gitignore
   git status
   nano .gitignore
   ```
7. Create an empty repository on GitHub, then commit and push:
   ```bash
   git add .
   git commit -m "deploy seoul bike dashboard"
   git remote add origin <url of your GitHub repository>
   git push -u origin main
   ```
8. On GitHub, go to *Settings → Pages*, choose *Deploy from a branch*, branch `main`, folder `/docs`. After a few minutes your link appears there.

**Test before you send the link.** Open it in a **private browser window** (or on another member's device) and try every UI element. Check that the data loads and the models run. Ask someone outside your group to open it: if they cannot tell within a minute what the dashboard shows and what your verdict is, make it simpler.

**Sharing the link is mandatory.** Post it on our **Discord server** and paste it at the top of your **merge request description**, both by **Tuesday morning** at the latest (morning, not noon).

## Documentation

- Your class notebook and your drill of week 8
- marimo: [exporting to WebAssembly HTML](https://docs.marimo.io/guides/exporting/), [API reference](https://docs.marimo.io/api/)
- Altair: [example gallery](https://altair-viz.github.io/gallery/)
- statsmodels: [GLM](https://www.statsmodels.org/stable/glm.html), [families](https://www.statsmodels.org/stable/glm.html#families), [NegativeBinomial (to estimate α)](https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.NegativeBinomial.html)
- pandas: [`get_dummies`](https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html)
- Dataset: [UCI, Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)

A UI element only updates other cells when it is **defined in one cell** and its `.value` is **read in another cell**.

If you use AI for any part of the code, mark it as described in your drills README: `###` = written entirely by AI, `##` = written partially by AI.

## What to deliver

This repository contains a template notebook, `seoul_bike_dashboard.py`, with the libraries and the data loading. **Fill in this file. Do not rename it, and do not create another notebook.**

- **Each variable can be defined in only one cell.** Names starting with an underscore, like `_tmp`, are private to their cell.
- **Do not delete or change the existing cells.** Add your own cells below them.
- **Do not upload data files to this repository.**

## Commits

**Every member must commit their own work themselves** and have **at least one commit** on the group branch.

## How to submit

1. Clone this repository.
2. **One member** creates your group branch, named `group-x-solution` with your group number, and pushes it.
3. **Each member** commits their work on that branch **themselves**. Pull before you start editing and again before you push:
   ```bash
   git pull
   git add seoul_bike_dashboard.py
   git commit -m "<what you added> by <your name>"
   git push
   ```
4. Open a **merge request** from your group branch into `main`, titled `group-x` with your group number, with the **link to the deployed dashboard** at the top of the description.
5. Post the same link on our **Discord server**.
6. **Do not merge it.** The merge request is your submission.

## Deadline

Merge request and link on Discord: **Tuesday morning** at the latest.
