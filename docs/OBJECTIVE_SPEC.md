# PitchMetric FPL — Objective & Scoring Physics Specification

## 1. Player Expected Points Objective
- **Primary Target:** Conditional mean FPL points $\mathbb{E}[Y_{i,k+h} \mid \mathcal{F}_k]$ for every player $i$ across horizons $h \in \{1,\dots,6\}$ and cumulative 5-GW totals $\sum_{h=1}^{5} \mathbb{E}[Y_{i,k+h} \mid \mathcal{F}_k]$, strictly using information available before deadline $k$.
- **Primary Evaluation Metrics:**
  - **RMSE** (strictly proper for the mean) paired with **GW-clustered 95% bootstrap CIs** on identical pre-deadline observable populations (`All` and `Playable` = `minutes > 0` in `[k-4, k-1]`).
  - **Calibration:** Mean bias $\mathbb{E}[\hat{y} - y]$, calibration slope $\operatorname{Cov}(\hat{y}, y) / \operatorname{Var}(\hat{y}) \approx 1$, and band reliability.
  - **Probability Quality:** Brier score and skill score for `pStart`, `p60+`, `pPlay`, `CS` (GKP/DEF), and `DefCon` (DEF/MID/FWD).
  - **Distributional Quality (`h = 1`):** Analytic scenario-mixture discrete PMF over $[-4, 28]$ pts evaluated via `[p10, p90]` coverage (~80–90% on discrete integer points) and exact discrete **CRPS**.
  - *Informational Only:* MAE and `±2 pts` accuracy (reward the median, not the mean).

## 2. Exact Scoring Physics Invariants (2026/27 FPL Rules)
All scoring constants live in `server/scoringConfig.ts` (`FPL_2026_27_RULES`):
1. **Zero-Gating:** `liveAvailabilityFactor === 0` or `pPlay <= 0.001` forces every component and `expectedPoints` to exact `0`.
2. **Discrete Minute Scenarios:** Non-linear scoring events (`appearance`, `GC` penalty $-\lfloor G/2 \rfloor$, `saves` $+\lfloor S/3 \rfloor$, `DefCon` $+2 \cdot \mathbb{I}[D \ge \tau]$, and `CS`) are evaluated by mixing discrete `0' / cameo (<60') / 60+'` scenarios rather than applying non-linear transforms to $\mathbb{E}[\text{minutes}]$.
3. **On-Pitch Exposure & Red-Card Liability:**
   - Substituted-off players are not liable for goals conceded after leaving the pitch; dismissed players remain liable until full time (`90'`).
   - Scoreline draws use bivariate Dixon–Coles ($\rho < 0$) so low-scoring draws and correlated clean sheets are preserved.
4. **Complete Analytic Event Accounting:**
   - Includes negative tail EV (`otherEv <= 0`) for own goals ($-2$, positional exposure weighted) and missed penalties ($-2$), alongside yellow ($-1$) and red ($-3$) cards (`cardsExpected <= 0`).
   - `finishingMult` measures player finishing strictly relative to positional conversion: `(totGoals + 45) / (totXG * goalMult + 45)` clamped to `[0.92, 1.08]` (eliminating `finishingMult × goalConversion` double-counting).
   - No artificial `14.5` point ceiling (`[0, 25.0]`), preserving elite DGW rankings.
5. **Analytic vs. Match-Level Monte Carlo Parity:**
   - Outfield lineup sampling uses exact **Conditional Poisson Sampling (CPS)** calibrated to marginal `pStart` via elementary symmetric polynomials, and team assist probability matches `sum(E[assists]) / (0.972 * lambda)`.
   - Match conservation holds on every draw: $\sum_{i \in H} G_i + \sum_{j \in A} \text{OG}_j = \text{Score}_H$.

## 3. Exact Decision EV Objective (Implemented in Stage 5)
Given multi-horizon expected points $\mu_{i,w} = \mathbb{E}[Y_{i,k+w}]$ and play probabilities $p_{i,w} = P(\text{play}_{i,k+w})$ for week offset $w \in \{0,\dots,H-1\}$:

1. **Exact Armband Cascade:**
   - Standard GW: $\text{EV}_{\text{arm}}(C, V) = \mu_C + (1 - p_C)\,\mu_V$ (added on top of base XI EV; Triple Captain doubles the armband bonus to $2\mu_C + 2(1 - p_C)\mu_V$).
   - Evaluated consistently across **every** horizon week $w = 0,\dots,H-1$, not just $w = 0$.
2. **Exact Bench-Order Auto-Sub Cascade (Replaces `0.65` Fudge):**
   - GKP auto-sub: $\text{EV}_{\text{gkpSub}} = (1 - p_{G_1})\,\mu_{G_2}$.
   - Outfield auto-sub: exact expectation over missing starting outfielders, promoting bench slots $B_1 \to B_2 \to B_3$ in order subject to legal FPL formation constraints ($\ge 3\text{ DEF},\ \ge 2\text{ MID},\ \ge 1\text{ FWD}$), accounting for each bench player's own $p_{B_j}$ (if $B_1$ does not play, the slot cascades to $B_2$, then $B_3$).
3. **Per-Horizon Availability Recovery (Replaces Flat `0.85`):**
   - Uses Stage 4's horizon-specific $p_{i,w}$ (`horizonPPlay[w]`), falling back to a smooth recovery curve $1 - (1 - p_{i,0})\cdot 0.55^w$ only when per-horizon probabilities are unavailable.
4. **Explicit Decaying FT Option Value (Replaces `2.2` Roll Threshold):**
   - Banking an extra free transfer from $f \to \min(5, f+1)$ carries marginal option value $V_{\text{FT}}(f)$ decaying strictly from $f = 0$ to $V_{\text{FT}}(5) = 0$ (calibrated out-of-sample on 2024/25 replay).
5. **Chip Opportunity Cost & Official 2026/27 Rules:**
   - Two chip sets (`WC`, `FH`, `BB`, `TC`); first set expires at the **GW19 deadline**, second at **GW38**.
   - Banked FTs (up to 5) are **preserved** through Wildcard and Free Hit; no back-to-back Free Hit (including GW19 $\to$ GW20); Free Hit reverts the squad at $w+1$.
   - Chip activation compares immediate net EV gain against a remaining-half-season opportunity-cost reserve $R_{\text{chip}}(g_{\text{rem}})$ that decays monotonically to `0` at GW19 and GW38 expiry.
6. **Dominance-Safe Candidate Filtering:**
   - Removes hard EV-distorting cutoffs (`chanceOfPlaying < 75`, `expectedMinutes < 35`), pruning only zero-EV (`<= 0.01`) or strictly Pareto-dominated players at equal-or-higher price within the same position/club cap.
