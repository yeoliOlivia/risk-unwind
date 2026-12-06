"""
Regime detector: a 3-state hidden Markov model of the market (calm, volatile, dangerous)
- observation per day: (market return, market volatility)
- each state emits a normal distribution, fit with Baum-Welch
- daily state = most likely state given data up to that day only (filtered, no look-ahead)
- states are ordered by their mean volatility, so "dangerous" is the most volatile

Assumptions:
- Market return = average return of every stock in the panel that day (no index in the data)
- Volatility = SD of the last VOL_WINDOW market returns
- First fit on the first FIT_MIN_DAYS observations (the book's entry has to be after them), refit every REFIT_DAYS on
  every day so far; each block of days is labelled by the fit made before it, so nothing leaks back
- States are relative to the history seen so far: what was "dangerous" in mid 2007 is only
  "volatile" once the fit has seen late 2008
- Observations are scaled by the fit window's mean and SD
- The 3 fitted states are thirds of whatever history there is, so on quiet data they are all
  "calm": a state is named volatile / dangerous only when its mean volatility is APART x the calmest state's
- The top state has no ceiling (a crash the fit has not seen yet lands in it), so a day in the top state
  is named by its own volatility when that is above the state's mean
- A move up only counts after CONFIRM_DAYS in a row in the higher state (stops flicker)
- Own numpy Baum-Welch (no hmmlearn), covariances get a small floor so a state can't collapse
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

STATES = ("calm", "volatile", "dangerous")
VOL_WINDOW = 20
FIT_MIN_DAYS = 250   # observations before the first fit
CONFIRM_DAYS = 3
REFIT_DAYS = 63     # about a quarter
APART = (1.5, 2.5)  # a state is volatile / dangerous only if its volatility is this many x the calmest state's
COV_FLOOR = 1e-3    # on scaled observations

@dataclass
class Hmm:
    start: np.ndarray   # (K,) initial state probabilities
    trans: np.ndarray   # (K, K) trans[j, k] = P(next = k | now = j)
    means: np.ndarray   # (K, D)
    covs: np.ndarray    # (K, D, D)

    def log_emit(self, obs: np.ndarray) -> np.ndarray:
        """(T, K) log density of each observation under each state"""
        return np.column_stack([multivariate_normal.logpdf(obs, m, c, allow_singular=True)
                                for m, c in zip(self.means, self.covs)])

    def emit(self, obs: np.ndarray) -> np.ndarray:
        """(T, K) densities, each row divided by its biggest (only ratios within a day matter)"""
        log = self.log_emit(obs)
        return np.exp(log - log.max(axis=1, keepdims=True))

    def forward(self, obs: np.ndarray, start=None) -> np.ndarray:
        """Filtered P(state_t | obs up to t), (T, K); start = state probabilities the day before obs[0]"""
        emit = self.emit(obs)
        alpha = np.empty_like(emit)
        prior = self.start if start is None else start @ self.trans
        for t in range(len(obs)):
            alpha[t] = prior * emit[t]
            alpha[t] /= alpha[t].sum()
            prior = alpha[t] @ self.trans
        return alpha

def first_guess(obs: np.ndarray, k: int) -> Hmm:
    """States start as volatility thirds, sticky transitions"""
    d = obs.shape[1]
    groups = np.array_split(np.argsort(obs[:, -1]), k)  # last column = volatility
    stay = 0.95
    return Hmm(np.full(k, 1 / k), np.full((k, k), (1 - stay) / (k - 1)) + np.eye(k) * (stay - (1 - stay) / (k - 1)),
               np.array([obs[g].mean(axis=0) for g in groups]),
               np.array([np.cov(obs[g].T) + COV_FLOOR * np.eye(d) for g in groups]))

def fit(obs: np.ndarray, k: int = 3, max_iter: int = 100, tol: float = 1e-4, model: Hmm | None = None) -> Hmm:
    """Baum-Welch on (T, D) observations, from `model` if given; states come back ordered by volatility"""
    t_len, d = obs.shape
    floor = COV_FLOOR * np.eye(d)
    model = model or first_guess(obs, k)
    last = -np.inf
    for _ in range(max_iter):
        # E step: scaled forward and backward
        log = model.log_emit(obs)
        shift = log.max(axis=1)
        emit = np.exp(log - shift[:, None])
        a, b, c = np.empty((t_len, k)), np.ones((t_len, k)), np.empty(t_len)
        prior = model.start
        for t in range(t_len):
            a[t] = prior * emit[t]
            c[t] = a[t].sum()
            a[t] /= c[t]
            prior = a[t] @ model.trans
        for t in range(t_len - 2, -1, -1):
            b[t] = model.trans @ (emit[t + 1] * b[t + 1]) / c[t + 1]
        loglik = np.log(c).sum() + shift.sum()
        gamma = a * b                                                   # P(state_t | all obs)
        gamma /= gamma.sum(axis=1, keepdims=True)
        # P(state_t, state_t+1 | all), summed over t
        xi = model.trans * (a[:-1].T @ (emit[1:] * b[1:] / c[1:, None]))
        # M step
        weight = gamma.sum(axis=0)
        means = (gamma.T @ obs) / weight[:, None]
        covs = np.empty((k, d, d))
        for j in range(k):
            diff = obs - means[j]
            covs[j] = (gamma[:, j, None] * diff).T @ diff / weight[j] + floor
        model = Hmm(gamma[0], xi / xi.sum(axis=1, keepdims=True), means, covs)
        if loglik - last < tol:
            break
        last = loglik
    by_vol = np.argsort(model.means[:, -1])
    return Hmm(model.start[by_vol], model.trans[np.ix_(by_vol, by_vol)], model.means[by_vol], model.covs[by_vol])

def observations(market) -> pd.DataFrame:
    """(market return, market volatility) per day, days without a full volatility window dropped"""
    ret = market.returns.mean(axis=1).fillna(0.0)
    return pd.DataFrame({"ret": ret, "vol": ret.rolling(VOL_WINDOW).std()}).dropna()

def confirmed(states: pd.Series, days: int = CONFIRM_DAYS) -> pd.Series:
    """State after confirmation: a move (up or down) needs `days` in a row on the other side of the current state"""
    out, now = [], int(states.iloc[0])
    values = states.to_numpy()
    for i, s in enumerate(values):
        recent = values[max(0, i - days + 1): i + 1]
        if len(recent) == days and s != now:
            # up: every recent day at least that high; down: every recent day at most that low
            if s > now and recent.min() > now:
                now = int(recent.min())
            elif s < now and recent.max() < now:
                now = int(recent.max())
        out.append(now)
    return pd.Series(out, index=states.index)

def regimes(market, entry) -> pd.DataFrame | None:
    """
    Per day from `entry`: state (0, 1, 2 after confirmation), name, before (yesterday's name), prob (filtered, raw state)
    None if there are fewer than FIT_MIN_DAYS of observations before `entry`
    """
    kept = market.__dict__.setdefault("_regimes", {})  # same market + entry --> same answer, fit once
    if entry not in kept:
        kept[entry] = _regimes(market, entry)
    return kept[entry]

def _regimes(market, entry) -> pd.DataFrame | None:
    obs = observations(market)
    if int((obs.index < entry).sum()) < FIT_MIN_DAYS:
        return None
    n_before = FIT_MIN_DAYS  # start before entry, so the state on entry day has a history behind it
    raw = obs.to_numpy()
    states, probs, model, belief = [], [], None, None
    for i in range(n_before, len(obs), REFIT_DAYS):
        # refit on every day so far, then label the next block with that fit (day t only sees days <= t)
        mean, sd = raw[:i].mean(axis=0), raw[:i].std(axis=0)
        model = fit((raw[:i] - mean) / sd, model=None if model is None else model, max_iter=100 if model is None else 20)
        belief = model.forward((raw[:i] - mean) / sd)[-1]
        block = model.forward((raw[i:i + REFIT_DAYS] - mean) / sd, start=belief)
        vol = model.means[:, -1] * sd[-1] + mean[-1]  # each state's mean volatility, unscaled
        top = block.argmax(axis=1)
        # the top state has no ceiling: a day in it is judged on its own volatility if that is higher
        seen = np.where(top == len(vol) - 1, np.maximum(vol[top], raw[i:i + REFIT_DAYS, -1]), vol[top])
        states += np.searchsorted(APART, seen / vol[0], side="right").tolist()
        probs += block.max(axis=1).tolist()
    index = obs.index[n_before:]
    state = confirmed(pd.Series(states, index=index))
    out = pd.DataFrame({"state": state, "name": [STATES[s] for s in state], "prob": probs}, index=index)
    out["before"] = out["name"].shift()
    return out.loc[out.index >= entry]
