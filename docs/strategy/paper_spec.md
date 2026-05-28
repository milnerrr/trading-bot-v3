# Paper Spec: Intraday Momentum Noise Boundary (Zarattini-Aziz-Barbon)

## Source documents

1. Carlo Zarattini, Andrew Aziz, Andrea Barbon, *Beat the Market: An Effective Intraday Momentum Strategy for S&P500 ETF (SPY)*.
   - First version: May 10, 2024
   - Revision used for exact formulas below: February 3, 2025
   - SSRN abstract: https://ssrn.com/abstract=4824172
   - DOI: http://dx.doi.org/10.2139/ssrn.4824172
2. Same paper's 2025 revision section introducing the VWAP trailing-stop refinement (treated here as the 2025 follow-on logic).

---

## Boundary formula (exact mathematical spec)

Let:
- \( O_t \): today's open (09:30)
- \( C_{t-1} \): prior close (16:00)
- \( C_{t-i,\tau} \): close at intraday time \( \tau \) on day \( t-i \)

### Step 1: Intraday move input

For each lookback day \( i \in \{1,\dots,14\} \) and intraday time \( \tau \):

\[
\text{move}_{t-i,\tau}=\left|\frac{C_{t-i,\tau}}{O_{t-i}}-1\right|
\]

### Step 2: Average movement at time-of-day

\[
\sigma_{t,\tau}=\frac{1}{14}\sum_{i=1}^{14}\text{move}_{t-i,\tau}
\]

### Step 3: Gap-adjusted boundaries

\[
\text{UpperBound}_{t,\tau}=\max(O_t,C_{t-1})\cdot(1+\sigma_{t,\tau})
\]
\[
\text{LowerBound}_{t,\tau}=\min(O_t,C_{t-1})\cdot(1-\sigma_{t,\tau})
\]

Noise area at time \( \tau \):

\[
\text{NoiseArea}_{t,\tau}=[\text{LowerBound}_{t,\tau},\text{UpperBound}_{t,\tau}]
\]

---

## Resolved questions

### 1) Is "average daily return" mean(|r|) or mean(r)?

**Answer:** It is based on **absolute** intraday moves, i.e., mean(\(|r|\)), not signed mean(\(r\)).

**Direct quote:**
- "For each day \( t-i \) and time-of-day HH:MM, calculate the **absolute move from Open** as ... where \( i=[1,14] \)."
- "For each time-of-day HH:MM, calculate the **average move over the last 14 days** as ..."

Interpretation: because the averaging input is an absolute move, the volatility/noise width term \( \sigma_{t,\tau} \) is non-directional.

### 2) Is the centring point today_open or prior_close?

**Answer:** The baseline description is open-anchored, but the **implemented revised boundary is centered using both** via max/min with prior close:
- upper side anchored to \( \max(O_t, C_{t-1}) \)
- lower side anchored to \( \min(O_t, C_{t-1}) \)

**Direct quotes:**
- "Using the Open of day \( t \), compute the Upper and Lower Boundaries as ..."
- "To make the evidence of potential imbalances more robust, we include the closing price in our calculation."
- "With these considerations, the revised mathematical equations ... are as follows:
  \( \text{UpperBound}_{t,HH:MM}=\max(\text{Open}_{t,9:30},\text{Close}_{t-1,16:00})\times(1+\sigma_{t,9:30-HH:MM}) \)
  and
  \( \text{LowerBound}_{t,HH:MM}=\min(\text{Open}_{t,9:30},\text{Close}_{t-1,16:00})\times(1-\sigma_{t,9:30-HH:MM}) \)."

Interpretation: this can produce asymmetric distances around any single center price when there is an overnight gap.

### 3) Exact exit logic in the 2024 paper (trailing stop spec)

**Answer (base model):**
- Positions are closed at market close or on crossover to opposite boundary.
- The trailing-stop interpretation discussed for the base model is effectively "stop at opposite band."
- Stop checks are executed only at semi-hourly decision times.

**Direct quotes:**
- "Positions are unwound either at market Close or if there is a crossover to the opposite boundary of the Noise Area."
- "In the event of such a crossover, the existing position is closed, and a new one is initiated in the opposite direction..."
- "Stop losses can also be triggered only on semi-hourly intervals."
- "The base strategy uses the opposite band as a trailing stop."

### 4) Exact exit logic in the 2025 follow-on (VWAP-based)

**Answer:** The VWAP refinement defines dynamic trailing stops as:

\[
\text{LongTrailingStop}_{t,\tau}=\max(\text{UB}_{t,\tau},\text{VWAP}_{t,\tau})
\]
\[
\text{ShortTrailingStop}_{t,\tau}=\min(\text{LB}_{t,\tau},\text{VWAP}_{t,\tau})
\]

and closes when price crosses the relevant stop.

**Direct quotes:**
- "We have chosen to integrate VWAP as a trailing stop for intraday trend exposures."
- "Once a position is established, as soon as the price crosses either the curent band or the VWAP, the position is closed."
- "Mathematically, the trailing stops for long and short postions are defined as:
  Long TrailingStop ... = max(UB..., VWAP...)
  Short TrailingStop ... = min(LB..., VWAP...)."

---

## Notes

- The 2025 VWAP exit logic above comes from the February 3, 2025 revision text of the Zarattini-Aziz-Barbon paper itself, where the VWAP trailing-stop enhancement is formalized.
- Typos such as "compupted", "curent", and "postions" are preserved in quoted phrases as they appear in source text.
