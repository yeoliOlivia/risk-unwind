"""
Regime detector: a 3-state HMM (calm, volatile, dangerous)

Assumptions:
- Market return = average return of every stock in the panel that day 
- States are relative to history so far
- The top state has no ceiling 
- Uses numpy Baum-Welch (no hmmlearn)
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
REFIT_DAYS = 63     # quarter
APART = (1.5, 2.5)  # dangerous if volatility > 2.5 * calm, volatile if > 1.5 * calm
COV_FLOOR = 1e-3 

@dataclass
class Hmm:
    start: np.ndarray
    trans: np.ndarray
    means: np.ndarray
    covs: np.ndarray 

    def log_emit(self, obs: np.ndarray) -> np.ndarray:
        return np.column_stack([multivariate_normal.logpdf(obs, m, c, allow_singular=True)
                                for m, c in zip(self.means, self.covs)])

    def emit(self, obs: np.ndarray) -> np.ndarray:
        """(T, K) densities, each row divided by its biggest (only ratios within a day matter)"""
        log = self.log_emit(obs)
        return np.exp(log - log.max(axis=1, keepdims=True))

    def forward(self, obs: np.ndarray, start=None) -> np.ndarray:
        """ 
        P(state_t | obs up to t), (T, K)
        start = state probabilities the day before obs[0]
        """
        emit = self.emit(obs)
        alpha = np.empty_like(emit)
        prior = self.start if start is None else start @ self.trans
        for t in range(len(obs)):
            alpha[t] = prior * emit[t]
            alpha[t] /= alpha[t].sum()
            prior = alpha[t] @ self.trans
        return alpha

def first_guess(obs: np.ndarray, k: int) -> Hmm:
    # States start as volatility thirds
    d = obs.shape[1]
    groups = np.array_split(np.argsort(obs[:, -1]), k)  
    # last column = volatility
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
        gamma = a * b  
        gamma /= gamma.sum(axis=1, keepdims=True)
        # P(state_t, state_t+1 | all), summed over t
        xi = model.trans * (a[:-1].T @ (emit[1:] * b[1:] / c[1:, None]))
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
    """(market return, market volatility) per day"""
    ret = market.returns.mean(axis=1).fillna(0.0)
    return pd.DataFrame({"ret": ret, "vol": ret.rolling(VOL_WINDOW).std()}).dropna()

def confirmed(states: pd.Series, days: int = CONFIRM_DAYS) -> pd.Series:
    """Finds state after confirmation"""
    out, now = [], int(states.iloc[0])
    values = states.to_numpy()
    for i, s in enumerate(values):
        recent = values[max(0, i - days + 1): i + 1]
        if len(recent) == days and s != now:
            # up: every recent day > high
            # down: every recent day < low
            if s > now and recent.min() > now:
                now = int(recent.min())
            elif s < now and recent.max() < now:
                now = int(recent.max())
        out.append(now)
    return pd.Series(out, index=states.index)

def regimes(market, entry) -> pd.DataFrame | None:
    """
    State (0, 1, 2 after confirmation)
    """
    kept = market.__dict__.setdefault("_regimes", {})  
    if entry not in kept:
        kept[entry] = _regimes(market, entry)
    return kept[entry]

def _regimes(market, entry) -> pd.DataFrame | None:
    obs = observations(market)
    if int((obs.index < entry).sum()) < FIT_MIN_DAYS:
        return None
    # start before entry so theres history
    n_before = FIT_MIN_DAYS  
    raw = obs.to_numpy()
    states, probs, model, belief = [], [], None, None
    for i in range(n_before, len(obs), REFIT_DAYS):
        # refit on every day so far
        mean, sd = raw[:i].mean(axis=0), raw[:i].std(axis=0)
        model = fit((raw[:i] - mean) / sd, model=None if model is None else model, max_iter=100 if model is None else 20)
        belief = model.forward((raw[:i] - mean) / sd)[-1]
        block = model.forward((raw[i:i + REFIT_DAYS] - mean) / sd, start=belief)
        vol = model.means[:, -1] * sd[-1] + mean[-1]  # unscaled vol of each state
        top = block.argmax(axis=1)
        seen = np.where(top == len(vol) - 1, np.maximum(vol[top], raw[i:i + REFIT_DAYS, -1]), vol[top])
        states += np.searchsorted(APART, seen / vol[0], side="right").tolist()
        probs += block.max(axis=1).tolist()
    index = obs.index[n_before:]
    state = confirmed(pd.Series(states, index=index))
    out = pd.DataFrame({"state": state, "name": [STATES[s] for s in state], "prob": probs}, index=index)
    out["before"] = out["name"].shift()
    return out.loc[out.index >= entry]
