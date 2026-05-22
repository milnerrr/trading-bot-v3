"""Gaussian HMM volatility regime engine — filtered (forward-only) inference, BIC selection."""

from __future__ import annotations

import json
import logging
import os
import pickle
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from config import HMM as HMM_CFG
from config import RISK, STRATEGY

logger = logging.getLogger(__name__)

# Labels sorted by ascending mean **return** (low → high). Strategy layers re-sort by vol independently.
REGIME_LABELS_BY_COUNT: Dict[int, Tuple[str, ...]] = {
    3: ("BEAR", "NEUTRAL", "BULL"),
    4: ("CRASH", "BEAR", "BULL", "EUPHORIA"),
    5: ("CRASH", "BEAR", "NEUTRAL", "BULL", "EUPHORIA"),
    6: ("CRASH", "STRONG_BEAR", "WEAK_BEAR", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"),
    7: ("CRASH", "STRONG_BEAR", "WEAK_BEAR", "NEUTRAL", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"),
}


def bic_gaussian_hmm_full(
    n_components: int,
    n_features: int,
    log_likelihood: float,
    n_samples: int,
) -> float:
    """BIC = -2 * log(L) + p * log(n)."""
    p = (n_components - 1)  # startprob (simplex)
    p += n_components * (n_components - 1)  # rows of transmat sum to 1
    p += n_components * n_features  # means
    p += n_components * n_features * (n_features + 1) // 2  # full symmetric cov
    return -2.0 * log_likelihood + float(p) * np.log(max(n_samples, 1))


def _stable_covariance(cov: np.ndarray, ridge: float) -> np.ndarray:
    d = cov.shape[-1]
    return cov + np.eye(d, dtype=float) * ridge


def _gaussian_hmm_ctor(
    *,
    n_components: int,
    covariance_type: str,
    n_iter: int,
    tol: float,
    random_state: int,
    floor: float,
    init_params: str,
    params: str,
) -> GaussianHMM:
    """Construct ``GaussianHMM`` with ``min_covar`` or ``reg_covar`` depending on hmmlearn version."""
    kw = dict(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        tol=tol,
        random_state=random_state,
        init_params=init_params,
        params=params,
    )
    try:
        return GaussianHMM(**kw, min_covar=floor)
    except TypeError:
        return GaussianHMM(**kw, reg_covar=floor)


@dataclass
class RegimeInfo:
    """Static metadata per semantic regime (sorted by mean return ascending at train time)."""

    regime_id: int
    regime_name: str
    expected_return: float
    expected_volatility: float
    recommended_strategy_type: str = "volatility_scaled"
    max_leverage_allowed: float = 1.0
    max_position_size_pct: float = 0.15
    min_confidence_to_act: float = 0.55


@dataclass
class RegimeState:
    """Filtered state at one bar (semantic ordering)."""

    label: str
    state_id: int
    probability: float
    state_probabilities: np.ndarray  # shape (n_regimes,) semantic order
    is_confirmed: bool = True
    consecutive_bars: int = 0
    uncertainty_size_multiplier: float = 1.0
    flickering: bool = False


class VolatilityHmmEngine:
    """Gaussian HMM trained on standardized features; **volatility regimes** via returns/vol proxies.

    Live/backtest inference uses **forward filtering only** (no Viterbi / ``predict`` on the full sequence).
    """

    def __init__(
        self,
        *,
        n_candidates: Optional[Sequence[int]] = None,
        n_init: Optional[int] = None,
        covariance_type: Optional[str] = None,
        min_covar: float = 1e-6,
        random_state: int = 42,
    ) -> None:
        cfg = HMM_CFG
        self.n_candidates = list(n_candidates if n_candidates is not None else cfg.n_candidates)
        self.n_init = int(n_init if n_init is not None else cfg.n_init)
        self.covariance_type = str(covariance_type if covariance_type is not None else cfg.covariance_type)
        self.min_covar = min_covar
        self.random_state_base = random_state

        self.model_: Optional[GaussianHMM] = None
        self._bic_by_component: Dict[int, Tuple[float, int]] = {}  # n -> (best bic, winner_init_idx)
        self._bic_log_all: Dict[int, List[float]] = {}
        self._training_meta: Dict[str, Any] = {}
        self._order_states_by_return: Optional[np.ndarray] = None  # semantic_id -> model_state_index
        self._regime_infos: List[RegimeInfo] = []
        self.n_features_: int = 0

        # Online stability/flicker
        self._confirmed_semantic: Optional[int] = None
        self._candidate_semantic: Optional[int] = None
        self._candidate_streak: int = 0
        self._confirmed_streak_bars: int = 0
        self._raw_history: List[int] = []
        self._confirmed_changed_flag: bool = False
        self._last_fit_sample_count: int = 0

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        log_returns_1d: np.ndarray,
        *,
        min_train_bars_override: Optional[int] = None,
    ) -> "VolatilityHmmEngine":
        """Fit best HMM by BIC. ``X`` is (n_samples, n_features) without NaNs.

        ``log_returns_1d`` same length rows for causal labelling of states by mean return.

        ``min_train_bars_override`` lowers the minimum row count (e.g. walk-forward IS windows)
        without mutating global ``config.HMM.min_model_train_bars``.
        """
        if len(X) != len(log_returns_1d):
            raise ValueError("X and log_returns_1d must have same length.")
        min_bars = int(min_train_bars_override) if min_train_bars_override is not None else int(
            HMM_CFG.min_model_train_bars)
        if len(X) < min_bars:
            raise ValueError(f"Need at least {min_bars} samples to train; got {len(X)}.")
        self._last_fit_sample_count = int(len(X))

        self.n_features_ = X.shape[1]
        best_global: Tuple[float, GaussianHMM, int, Dict[str, Any]] | None = None
        bic_all_log: Dict[int, List[float]] = {}

        for n_comp in self.n_candidates:
            bics_this_n: List[float] = []
            best_for_n = None  # type: Optional[Tuple[float, GaussianHMM, Dict[str, Any]]]
            for init_i in range(self.n_init):
                rs = self.random_state_base + 17 * n_comp + init_i
                hmm = _gaussian_hmm_ctor(
                    n_components=n_comp,
                    covariance_type=self.covariance_type,
                    n_iter=300,
                    tol=1e-4,
                    random_state=rs,
                    floor=self.min_covar,
                    init_params="stmc",
                    params="stmc",
                )
                hmmlearn_base_logger = logging.getLogger("hmmlearn.base")
                prev_hmmlearn_level = hmmlearn_base_logger.level
                try:
                    hmmlearn_base_logger.setLevel(logging.ERROR)
                    hmm.fit(X)
                finally:
                    hmmlearn_base_logger.setLevel(prev_hmmlearn_level)
                ll = hmm.score(X)
                bic_val = bic_gaussian_hmm_full(n_comp, self.n_features_, ll, len(X))
                converged = bool(getattr(hmm.monitor_, "converged", True))
                n_iter = int(getattr(hmm.monitor_, "iter", 0))
                bics_this_n.append(bic_val)
                if not converged:
                    logger.warning(
                        "HMM candidate non-converged n_components=%d init=%d iters=%d log_lik=%.4f bic=%.4f",
                        n_comp,
                        init_i,
                        n_iter,
                        ll,
                        bic_val,
                    )

                logger.info(
                    "HMM train cand n_components=%d init=%d log_lik=%.4f bic=%.4f converged=%s iters=%d",
                    n_comp,
                    init_i,
                    ll,
                    bic_val,
                    converged,
                    n_iter,
                )

                if best_for_n is None or bic_val < best_for_n[0]:
                    best_for_n = (
                        bic_val,
                        hmm,
                        {
                            "log_likelihood": ll,
                            "bic": bic_val,
                            "converged": converged,
                            "iterations": n_iter,
                            "init": init_i,
                        },
                    )

            assert best_for_n is not None
            bic_all_log[n_comp] = bics_this_n
            self._bic_by_component[n_comp] = (best_for_n[0], best_for_n[2]["init"])
            logger.info(
                "HMM BIC summary n_components=%d: all_bics=%s selected_init=%d best_bic=%.4f",
                n_comp,
                [round(b, 2) for b in bics_this_n],
                best_for_n[2]["init"],
                best_for_n[0],
            )

            if best_global is None or best_for_n[0] < best_global[0]:
                best_global = (best_for_n[0], best_for_n[1], n_comp, best_for_n[2])

        assert best_global is not None
        bic_sel, self.model_, n_sel, meta = best_global
        self._bic_log_all = bic_all_log
        self._training_meta = {
            "bic_selected": bic_sel,
            "n_components": n_sel,
            "n_features": self.n_features_,
            "n_regimes": n_sel,
            "bic": bic_sel,
            "training_date": datetime.now(timezone.utc).isoformat(),
            "labels": REGIME_LABELS_BY_COUNT.get(n_sel, tuple(f"REGIME_{i}" for i in range(n_sel))),
            "log_likelihood": meta["log_likelihood"],
            "converged": meta["converged"],
            "iterations": meta["iterations"],
            "covariance_type": self.covariance_type,
        }
        logger.info(
            "HMM selected n_components=%d bic=%.4f log_lik=%.4f",
            n_sel,
            bic_sel,
            meta["log_likelihood"],
        )

        self._order_states_by_return = self._compute_return_order(X, log_returns_1d)
        self._regime_infos = self._build_regime_infos(
            n_sel, log_returns_1d, self._assignments_filtered_train(X)
        )
        self.reset_filter_state()
        return self

    def _log_emission_row(self, x: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        n = self.model_.n_components
        out = np.empty(n, dtype=float)
        for k in range(n):
            cov = _stable_covariance(self.model_.covars_[k], self.min_covar)
            out[k] = multivariate_normal.logpdf(x, mean=self.model_.means_[k], cov=cov, allow_singular=False)
        return out

    def _log_emission_matrix(self, X: np.ndarray) -> np.ndarray:
        T = len(X)
        n = self.model_.n_components  # type: ignore[union-attr]
        grid = np.empty((T, n), dtype=float)
        for t in range(T):
            grid[t] = self._log_emission_row(X[t])
        return grid

    def forward_filtered_probabilities(self, X: np.ndarray) -> np.ndarray:
        """P(S_t = k | obs_{1:t}) for each t — **filtered**, causal. Shape ``(T, n_components)`` model order."""
        if self.model_ is None:
            raise RuntimeError("Model not trained.")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        T, n_c = len(X), self.model_.n_components
        log_pi = np.log(np.clip(self.model_.startprob_, 1e-300, None))
        log_a = np.log(np.clip(self.model_.transmat_, 1e-300, None))
        log_b = self._log_emission_matrix(X)
        probs = np.empty((T, n_c), dtype=float)
        log_joint0 = log_pi + log_b[0]
        log_norm0 = logsumexp(log_joint0)
        log_filt = log_joint0 - log_norm0
        probs[0] = np.exp(log_filt)
        for t in range(1, T):
            log_joint = np.empty(n_c, dtype=float)
            for j in range(n_c):
                log_joint[j] = logsumexp(log_filt + log_a[:, j]) + log_b[t, j]
            log_norm = logsumexp(log_joint)
            log_filt = log_joint - log_norm
            probs[t] = np.exp(log_filt)
        return probs

    def semantic_probabilities(self, model_probs: np.ndarray) -> np.ndarray:
        """Reorder columns so index ``k`` is the k-th regime by ascending mean return (semantic k)."""
        if self._order_states_by_return is None:
            raise RuntimeError("Return order unknown — train first.")
        if model_probs.ndim == 1:
            return model_probs[self._order_states_by_return].copy()
        return model_probs[:, self._order_states_by_return].copy()

    def _assignments_filtered_train(self, X: np.ndarray) -> np.ndarray:
        probs = self.forward_filtered_probabilities(X)
        raw = np.argmax(probs, axis=1)
        return raw

    def _compute_return_order(self, X: np.ndarray, log_returns_1d: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        probs = self.forward_filtered_probabilities(X)
        assigns = np.argmax(probs, axis=1)
        means: Dict[int, float] = {}
        for k in range(self.model_.n_components):
            mask = assigns == k
            if mask.any():
                means[k] = float(np.mean(log_returns_1d[mask]))
            else:
                means[k] = 0.0
        sorted_states = sorted(means.keys(), key=lambda kk: means[kk])
        return np.asarray(sorted_states, dtype=int)

    def _build_regime_infos(
        self,
        n_components: int,
        log_returns_1d: np.ndarray,
        model_assignments: np.ndarray,
    ) -> List[RegimeInfo]:
        assert self._order_states_by_return is not None
        labels = REGIME_LABELS_BY_COUNT.get(n_components)
        if labels is None:
            labels = tuple(f"REGIME_{i}" for i in range(n_components))

        infos: List[RegimeInfo] = []
        for sem_id, model_st in enumerate(self._order_states_by_return):
            mask = model_assignments == model_st
            if mask.any():
                er = float(np.mean(log_returns_1d[mask]))
                ev = float(np.std(log_returns_1d[mask], ddof=0))
            else:
                er, ev = 0.0, 0.0
            name = labels[sem_id] if sem_id < len(labels) else f"REGIME_{sem_id}"
            infos.append(
                RegimeInfo(
                    regime_id=sem_id,
                    regime_name=name,
                    expected_return=er,
                    expected_volatility=ev,
                    max_leverage_allowed=float(RISK.max_leverage),
                    max_position_size_pct=float(RISK.max_single_position),
                    min_confidence_to_act=float(HMM_CFG.min_confidence),
                )
            )
        return infos

    # ------------------------------------------------------------------
    # Prediction & stability
    # ------------------------------------------------------------------

    def predict_regime_filtered(self, features_up_to_now: np.ndarray) -> np.ndarray:
        """Argmax semantic regime ID at each ``t`` using **only** observations ``0..t`` (forward filtering)."""
        probs = self.forward_filtered_probabilities(features_up_to_now)
        sem_p = self.semantic_probabilities(probs)
        return np.argmax(sem_p, axis=1)

    def predict_regime_proba(self, features_up_to_now: np.ndarray) -> np.ndarray:
        """Semantic filtered probabilities ``(T, n_regimes)``."""
        probs = self.forward_filtered_probabilities(features_up_to_now)
        return self.semantic_probabilities(probs)

    def get_transition_matrix(self) -> np.ndarray:
        """Learned transition matrix (model internal state ids, not semantic order)."""
        if self.model_ is None:
            raise RuntimeError("Model not trained.")
        return np.array(self.model_.transmat_, copy=True)

    def get_regime_stability(self) -> int:
        """Consecutive bars raw filtered state has matched the **confirmed** regime."""
        return int(self._confirmed_streak_bars)

    def get_transition_matrix_semantic(self) -> np.ndarray:
        """Transition matrix reordering indices to semantic (return-sorted) order."""
        ord_ = self._order_states_by_return
        assert ord_ is not None and self.model_ is not None
        a = np.array(self.model_.transmat_, dtype=float)
        return a[np.ix_(ord_, ord_)]

    def get_regime_flicker_change_count(self) -> int:
        """Raw filtered regime **changes** within the trailing ``flicker_window`` (integer count)."""
        return int(self._flicker_change_count())

    def get_regime_flicker_rate_per_window(self) -> float:
        """Changes per bar slot in the flicker window (``count / flicker_window``)."""
        w = max(int(HMM_CFG.flicker_window), 1)
        return float(self.get_regime_flicker_change_count()) / float(w)

    def get_regime_flicker_rate(self) -> float:
        """Return the same value as :meth:`get_regime_flicker_change_count`.

        This backward-compatible alias is not a bounded rate.
        """
        return float(self.get_regime_flicker_change_count())

    def is_flickering(self) -> bool:
        thr = int(HMM_CFG.flicker_threshold)
        return self._flicker_change_count() > thr

    def detect_regime_change(self) -> bool:
        """True only when **confirmed** regime differs from previously confirmed regime."""
        return bool(getattr(self, "_confirmed_changed_flag", False))

    @staticmethod
    def retrain_due(bars_since_last_fit: int, interval: Optional[int] = None) -> bool:
        """Expanding-window refit cue using ``config.HMM.retrain_interval_bars``."""
        iv = int(interval if interval is not None else HMM_CFG.retrain_interval_bars)
        return bars_since_last_fit >= iv

    def reset_filter_state(self) -> None:
        self._confirmed_semantic = None
        self._candidate_semantic = None
        self._candidate_streak = 0
        self._confirmed_streak_bars = 0
        self._raw_history = []
        self._confirmed_changed_flag = False

    def _flicker_change_count(self) -> int:
        w = int(HMM_CFG.flicker_window)
        hist = self._raw_history[-w:]
        if len(hist) < 2:
            return 0
        return sum(1 for i in range(1, len(hist)) if hist[i] != hist[i - 1])

    def _apply_stability_posterior(self, probs_semantic: np.ndarray) -> Tuple[RegimeState, int]:
        """Return displayed RegimeState and raw-argmax semantic id."""
        self._confirmed_changed_flag = False
        raw_id = int(np.argmax(probs_semantic))
        self._raw_history.append(raw_id)

        flick = self.is_flickering()
        if flick:
            logger.warning(
                "Regime instability: flicker_window=%d change_count=%.0f > threshold=%d — uncertainty sizing",
                HMM_CFG.flicker_window,
                self.get_regime_flicker_change_count(),
                HMM_CFG.flicker_threshold,
            )

        n_stab = max(1, int(HMM_CFG.stability_bars))
        mult = 1.0
        confirmed_display = True
        output_id = raw_id

        if self._confirmed_semantic is None:
            self._confirmed_semantic = raw_id
            self._candidate_semantic = raw_id
            self._candidate_streak = 0
            self._confirmed_streak_bars = 1
            logger.info(
                "Regime initial confirmation: semantic_id=%d (%s)",
                raw_id,
                self._semantic_name(raw_id),
            )
        else:
            if raw_id == self._confirmed_semantic:
                self._candidate_semantic = raw_id
                self._candidate_streak = 0
                self._confirmed_streak_bars += 1
                output_id = self._confirmed_semantic
            else:
                self._confirmed_streak_bars = 0
                if self._candidate_semantic is None or raw_id != self._candidate_semantic:
                    self._candidate_semantic = raw_id
                    self._candidate_streak = 1
                else:
                    self._candidate_streak += 1

                if self._candidate_streak >= n_stab:
                    prev = int(self._confirmed_semantic)
                    new = int(self._candidate_semantic)
                    if new != prev:
                        logger.warning(
                            "Regime change: %s -> %s (semantic %d -> %d) after %d bars",
                            self._semantic_name(prev),
                            self._semantic_name(new),
                            prev,
                            new,
                            n_stab,
                        )
                        self._confirmed_semantic = new
                        self._confirmed_changed_flag = True
                        logger.info(
                            "Regime confirmation: %s (semantic_id=%d)",
                            self._semantic_name(new),
                            new,
                        )
                    output_id = int(self._confirmed_semantic)
                    self._confirmed_streak_bars = 1
                else:
                    output_id = int(self._confirmed_semantic)
                    confirmed_display = False
                    mult *= float(HMM_CFG.transition_uncertainty_size_mult)
                    logger.warning(
                        "Regime transition pending: raw=%s (%d) vs confirmed=%s — size mult=%.2f",
                        self._semantic_name(raw_id),
                        raw_id,
                        self._semantic_name(output_id),
                        mult,
                    )

        if flick:
            mult *= float(STRATEGY.orchestrator_uncertainty.uncertainty_size_mult)

        prob_out = float(probs_semantic[output_id]) if output_id < len(probs_semantic) else 0.0
        rs = RegimeState(
            label=str(self._semantic_name(output_id)),
            state_id=output_id,
            probability=prob_out,
            state_probabilities=probs_semantic.copy(),
            is_confirmed=confirmed_display and not flick,
            consecutive_bars=int(self._confirmed_streak_bars),
            uncertainty_size_multiplier=float(mult),
            flickering=flick,
        )
        return rs, raw_id

    def _semantic_name(self, sem_id: int) -> str:
        if self.model_ is None:
            return str(sem_id)
        if self._regime_infos and 0 <= sem_id < len(self._regime_infos):
            return self._regime_infos[sem_id].regime_name
        labels = REGIME_LABELS_BY_COUNT.get(int(self.model_.n_components))
        if labels is not None and 0 <= sem_id < len(labels):
            return labels[sem_id]
        return str(sem_id)

    def predic_regime_filtered(
        self,
        features_up_to_now: np.ndarray,
    ) -> np.ndarray:
        """Alias spelling from spec — same as :meth:`predict_regime_filtered`."""
        return self.predict_regime_filtered(features_up_to_now)

    def update_online(self, x_row: np.ndarray) -> RegimeState:
        """Incremental forward step + stability; feed one standardized feature row at a time."""
        x_row = np.asarray(x_row, dtype=float).reshape(1, -1)
        if self.model_ is None:
            raise RuntimeError("Model not trained.")

        probs_t = self.forward_filtered_probabilities(x_row)[0]
        sem_p = self.semantic_probabilities(probs_t)
        rs, _ = self._apply_stability_posterior(sem_p)
        return rs

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------

    def default_model_dir(self) -> str:
        root = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(root, HMM_CFG.model_dir)

    def save(self, path: Optional[str] = None) -> str:
        if self.model_ is None:
            raise RuntimeError("No model to save.")
        dir_ = path or os.path.join(self.default_model_dir(), "volatility_hmm.pkl")
        os.makedirs(os.path.dirname(dir_), exist_ok=True)
        payload = {
            "model": self.model_,
            "order_states_by_return": self._order_states_by_return,
            "bic_by_component": self._bic_by_component,
            "bic_log_all": self._bic_log_all,
            "training_meta": self._training_meta,
            "regime_infos": self._regime_infos,
            "n_features": self.n_features_,
            "filter_state": {
                "confirmed_semantic": self._confirmed_semantic,
                "candidate_semantic": self._candidate_semantic,
                "candidate_streak": int(self._candidate_streak),
                "confirmed_streak_bars": int(self._confirmed_streak_bars),
                "raw_history": list(self._raw_history[-5000:]),
            },
        }
        with open(dir_, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved HMM artefact to %s", dir_)
        self._write_meta_json(dir_)
        return dir_

    def _write_meta_json(self, pkl_path: str) -> None:
        meta_path = f"{os.path.splitext(pkl_path)[0]}.meta.json"
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        commit = ""
        try:
            commit = subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
        except Exception:
            commit = ""
        # Asset market / training symbol — populated from config at save time
        # so consumers can detect a model trained against the wrong market.
        try:
            from config import ASSET_MARKET as _ASSET_MARKET
        except Exception:
            _ASSET_MARKET = "equities"
        doc = {
            "training_date_utc": self._training_meta.get("training_date"),
            "n_components": self._training_meta.get("n_components"),
            "n_features": self._training_meta.get("n_features"),
            "bic_selected": self._training_meta.get("bic_selected"),
            "log_likelihood": self._training_meta.get("log_likelihood"),
            "bic_by_component": {str(k): {"bic": v[0], "init": v[1]} for k, v in self._bic_by_component.items()},
            "bic_table_all": {str(k): [float(x) for x in vals] for k, vals in self._bic_log_all.items()},
            "labels": list(self._training_meta.get("labels", []) or []),
            "feature_engine_mode": getattr(HMM_CFG, "feature_engine_mode", "full"),
            "training_timeframe": getattr(HMM_CFG, "training_timeframe", "1Day"),
            "training_symbol": str(getattr(HMM_CFG, "training_symbol", "") or ""),
            "asset_market": str(_ASSET_MARKET),
            "git_commit": commit,
            "saved_model_path": pkl_path,
        }
        try:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2, default=str)
            logger.info("Wrote HMM metadata %s", meta_path)
        except Exception as exc:
            logger.warning("Could not write HMM meta json: %s", exc)

    @classmethod
    def load(cls, path: str) -> "VolatilityHmmEngine":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        eng = cls()
        eng.model_ = payload["model"]
        eng._order_states_by_return = payload["order_states_by_return"]
        eng._bic_by_component = payload.get("bic_by_component", {})
        eng._bic_log_all = payload.get("bic_log_all", {})
        eng._training_meta = payload["training_meta"]
        eng._regime_infos = payload["regime_infos"]
        eng.n_features_ = int(payload["n_features"])
        fs = payload.get("filter_state")
        if isinstance(fs, dict):
            eng._restore_filter_state(fs)
        else:
            eng.reset_filter_state()
        return eng

    def _restore_filter_state(self, fs: Dict[str, Any]) -> None:
        self._confirmed_semantic = fs.get("confirmed_semantic")
        self._candidate_semantic = fs.get("candidate_semantic")
        self._candidate_streak = int(fs.get("candidate_streak") or 0)
        self._confirmed_streak_bars = int(fs.get("confirmed_streak_bars") or 0)
        rh = fs.get("raw_history") or []
        self._raw_history = [int(x) for x in rh] if rh else []
        self._confirmed_changed_flag = False


def train_hmm(
    X: np.ndarray,
    log_returns_1d: np.ndarray,
    **kwargs: Any,
) -> VolatilityHmmEngine:
    """Convenience: train engine and return instance."""
    fit_kw: Dict[str, Any] = {}
    if "min_train_bars_override" in kwargs:
        fit_kw["min_train_bars_override"] = int(kwargs.pop("min_train_bars_override"))
    eng = VolatilityHmmEngine(**kwargs)
    eng.fit(X, log_returns_1d, **fit_kw)
    return eng


def predict_regime_filtered(model: VolatilityHmmEngine, features_up_to_now: np.ndarray) -> np.ndarray:
    """Module-level API for tests — semantic regime IDs over time."""
    return model.predict_regime_filtered(features_up_to_now)
