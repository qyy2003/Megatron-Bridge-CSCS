# Meeting Outline & Script: What Makes Muon's Gradients Special — and How to Compress Them 11×

**Core thesis:** Muon equalizes step lengths across all singular directions. That single property creates a massive, deterministic **rank-1 ping-pong** that dominates gradient energy, hides the true descent ("river") in the tiny-energy tail, and flips gradient compression upside down—enabling a **Muon-aware codec + error feedback** that compresses cross-datacenter gradients to **1.42 bits/value (11.3× below `bf16`)** with near-zero loss penalty.

---

## 1. The Fact of Ping-Pong

*Key message: After ~55 steps, Muon's gradient flips sign on every single step—and it is a deterministic bounce, not batch noise.*

### Key Results (Qwen3.5-0.8B, `GLOBAL_DP=2`)
- **Abrupt sign flip at step ~57:** Whole-model lag-1 gradient cosine drops from `+0.85` to **`−0.80`** (`−0.62` to `−0.88` on *every* step from 100 to 2,000); lag-2 cosine is **`+0.6` to `+0.8`**.
- **Concentrated in rank 1:** The largest singular direction of each matrix holds **60–84%** of gradient energy and flips sign on **99–100%** of steps.
- **Spreads down the ranks:** By step 1,000 (0.8B), **99–100%** of top-10% directions land *uphill* after the step (`after/before ≈ −0.95`), **96%** in 10–25%, **88%** in 25–50%, and **74%** in the bottom half.
- **Mechanism:** Because Muon takes a fixed-length step $c\eta$ along every singular direction, any direction that reaches its optimum cannot stop—it enters a period-2 bounce:
  $$x = \delta \pm \frac{c\eta}{2}, \qquad \text{excess loss} \ge \frac{h(c\eta)^2}{8}$$
- **Why damping ping-pong is tricky:**
  - Shortening **top 25% × 0.25** from step 1,000 keeps a lasting **~142–145 step head start** (without slowing pace), while halving the whole step slows pace to ~94%.
  - Shortening from step 0 (`adapt`) fails badly (`+0.23` val loss at step 500), and a **sliding-mode boundary layer (`bl:k`)** gets an early warmup lead (`−0.08` to `−0.09` at steps 250–275) that **vanishes by step 700** (`bl:1`: `−0.0005`; chatter stays `1.00` uphill).
  - **Cause (re-sharpening):** Averaged over a hop, slow coordinates feel an implicit sharpness penalty $\frac{c^2\eta^2}{8} h$. Shortening $c$ relaxes this penalty, letting the loss surface **re-sharpen** until the hop returns at the shorter step length.

### Speaking Script
> "When we inspected Muon's cross-datacenter gradients to compress them, we found a surprise: from step 57 onward, the gradient flips sign on *every single step* (lag-1 cosine `−0.80`). Because Muon forces every singular direction to take the same step length, directions that reach their optimum can't stop—they hop back and forth across it. And you can't easily turn ping-pong off: when we damped it with a boundary layer, the early `−0.08` lead vanished by step 700 because hopping pushes weights into flatter regions—once you shorten the step, the surface re-sharpens and the bounce comes right back."

---

## 2. Understanding from the River-Valley Loss Landscape Perspective

*Key message: Unlike noisy SGD, Muon's "hill" oscillation is deterministic signal in rank 1, while the true "river" of training progress hides in `<0.1%` of the gradient's energy.*

### Key Results (0.8B & 9B vs. Wen et al. 2024)
- **Standard SGD river-valley picture:** Batch noise drives oscillation across sharp *hill* directions (excess loss $\propto \eta\sigma^2$) while weights drift along a flat, consistent *river*.
- **Muon's three phases:**
  1. **Steps ≤ 50 (Pure River):** True gradient is steady (`signal lag-1 = +0.92` to `+0.99`, **86%** slow ±5-step component) under high early noise ($r = 1.8\text{–}3.1$). *(This is the exact window where Adam beats Muon via sign-like first-order descent.)*
  2. **Steps 51–60 (The Flip Wave):** Not simultaneous—it ignites at **layer 3** (first full-attention layer, step 53.0) and spreads upward (~0.28 step/layer to layer 23 at 58.6) and downward to shallow GDN layers (layer 0 last at 68.8); MTP flips ~120 steps later.
  3. **Steps > 60 (Deterministic Hill + Hidden River):**
     - **Whole gradient looks like pure hill:** **68–87%** of true signal energy $|g|^2$ alternates every step (`signal lag-1 = −0.84` to `−0.92` on both 0.8B and 9B), while noise is only **2–12%** (0.8B) / **15–18%** (9B). Whole-vector slow river is **$\le 1\%$**.
     - **Where the river hides:** Rank 1 holds **45–71%** of $|g|^2$ and purely bounces (zero persistence). The **deep bulk ($\ge 10\%$ ranks)** holds **$\le 0.1\%$** of $|g|^2$ per bin, yet carries a **persistent same-sign river over 10–20 steps** (growing from **24% → 85%** of those bins' signal at constant LR) underneath a 1-step bounce.

### Speaking Script
> "In the SGD river-valley picture, oscillations across valley walls are driven by noise. In Muon, 70–87% of the *true signal* alternates deterministically, while noise is only 2–18%. In the whole gradient vector the river looks invisible (`≤1%`) because rank 1 dominates the energy and purely bounces. Once you split by rank bin, the river reappears in the deep bulk (`≥10%` ranks): each bin holds less than 0.1% of gradient energy, yet up to 85% of its signal keeps the same sign for 10–20 steps. Because Muon equalizes step lengths across all singular directions, actual training progress flows along that tiny-energy bulk river."

---

## 3. Cross-Scale Behavior, Batch Size, and SNR

*Key message: Clean ping-pong requires $\rho = h\eta/\sigma \approx 10$. As models scale or train longer at constant LR, the front recedes due to higher per-matrix noise (MoE / batch size) and falling deep-bin curvature ($h$).*

### Key Results (0.8B / 9B / 35B-A3B)
- **Clean-hop threshold:** Both toy theory and measurements agree that clean hopping (`uphill ≥ 0.9`) needs $\rho = h\eta/\sigma \approx 10$ (step response over noise std).
- **Front at end of warmup (step 490) → Recession at constant LR:**

| Model | Front at step 490 | Constant-LR trend | Whole-model $B_{\text{simple}}/B$ |
|---|---|---|---|
| **0.8B dense** | **50%** | Slowly recedes **50% → 25%** (~step 1,100+) | Plateaus `0.13–0.14` |
| **9B dense** | **25%** | Recedes **25% → 10%** (steps 560–1,000) | Rises `0.176 → 0.223` (×1.26) |
| **35B-A3B MoE** | **Rank 1** (experts) / **10%** (dense) | Experts lose rank 1 (~575); dense **10% → 1%** (to 1,500) | Experts **`2.6 → 3.9`** (72–80% noise) |

- **Driver 1 — Gradient Noise / Batch Size (explains 35B & 9B whole-model):**
  - 35B routed experts see ~1/32 of tokens → $B_{\text{simple}}/B = 2.6\text{–}3.9$ (only ~5× shared expert, not 32×, because routing gives cleaner per-token gradients).
  - **0.8B batch dial (`GBS 512 / 64 / 16`)** reproduces the entire scaling hierarchy; `GBS 16` matches 35B experts' uphill profile.
  - **35B 8× batch test (`GBS 4,096`):** Restores expert rank-1 hopping (**`0.76 → 0.95`**) and jumps the dense front from **`2% → 50%`** ($B_{\text{crit}} \approx 2,350\text{–}2,900$).
- **Driver 2 — Deep-Bin Curvature Flattening (explains 0.8B drift at flat noise):**
  - Direct measurement of same-batch step response $d \propto h\eta$ on 0.8B shows $d$ falls faster than noise $\sigma$ in deep bins: in 25–50%, $\rho_m = -\bar{d}/\sigma$ drops **`12.3 → 6.9 → 5.5`** (steps 500 / 1,000 / 1,500), crossing the threshold (~7–9). Basis overlap stays completely flat.
  - *(Note: On 9B, even as the front recedes—and even in `fc2` at $r \approx 1$—the deterministic bounce actually gets stronger: `signal lag-1 = −0.86 → −0.90`.)*

### Speaking Script
> "Across scales, clean hopping needs $\rho = h\eta/\sigma \approx 10$. At the end of warmup, the clean-hop front reaches 50% on 0.8B, 25% on 9B, and only rank 1 on 35B MoE experts. At constant LR, the front *recedes* in all three models for two reasons. First, gradient noise relative to batch size: 35B routed experts see ~1/32 of tokens ($B_{\text{simple}}/B = 2.6\text{–}3.9$), and jumping 35B to 8× batch (`GBS 4096`) immediately brings back expert rank-1 hopping (`0.76 → 0.95`) and pushes the dense front from 2% to 50%. Second, on 0.8B where whole-model noise is flat, direct probing shows deep-bin curvature $h$ flattens faster than noise falls, pulling $\rho_m$ from 12.3 down to 5.5 across the hop threshold."

---

## 4. Muon's Formula, the $z$-Transform Filter, and How Errors Affect $O$

*Key message: Muon applies two operators in series—(1) a **discrete-time LTI filter $H(z)$** (Nesterov EMA momentum) with a pole at $\mu$ and a phase-lead zero at $\frac{\mu}{1+\mu}$, and (2) **Newton–Schulz orthogonalization**, which normalizes every singular value to 1 and flips error sensitivity completely upside down.*

### Step 1: Muon's Difference Equations ($\mu = 0.95$)
At step $t$, the synced global gradient $G_t = (G_A + G_B)/2$ (after clipping by $c$) passes through:
$$M_t = \mu M_{t-1} + (1 - \mu)\,G_t$$
$$N_t = \mu M_t + (1 - \mu)\,G_t = \underbrace{\mu^2 M_{t-1}}_{90.25\%} + \underbrace{(1 - \mu^2) G_t}_{9.75\%}$$
$$O_t = \mathrm{NS}_5(N_t) \approx U V^\top \quad \text{where } N_t = U \Sigma V^\top$$

---

### Step 2: $z$-Transform Refresher — Momentum as a Lead-Lag Filter $H(z)$
Using the 1-step unit delay operator $z^{-1}$ ($X_{t-1} \leftrightarrow z^{-1} X(z)$):

1. **EMA state $M(z)$:**
   $$M(z) = \mu z^{-1} M(z) + (1 - \mu) G(z) \implies \frac{M(z)}{G(z)} = \frac{1 - \mu}{1 - \mu z^{-1}}$$

2. **Nesterov output $N(z)$:**
   $$H(z) = \frac{N(z)}{G(z)} = \mu \frac{1 - \mu}{1 - \mu z^{-1}} + (1 - \mu) = (1 - \mu)\,\frac{1 + \mu - \mu z^{-1}}{1 - \mu z^{-1}} = (1 - \mu^2)\,\frac{z - \frac{\mu}{1+\mu}}{z - \mu}$$

- **Pole–zero map (control-theory reading):**
  - **Pole at $z = \mu = 0.95$:** slow low-pass memory (time constant $\approx \frac{1}{1-\mu} = 20$ steps).
  - **Zero at $z = \frac{\mu}{1+\mu} \approx 0.487$:** Nesterov's **phase-lead zero** (heavy ball has no finite zero; this lead zero gives Nesterov $\ge 25^\circ$ better phase margin than heavy ball, preventing long-period ringing).
- **Frequency response $H(e^{j\omega})$ at the two key frequencies:**
  - **DC / steady "river" ($\omega = 0 \implies z = +1$):**
    $$H(1) = (1 - \mu)\,\frac{1 + \mu - \mu}{1 - \mu} = \mathbf{1.00} \quad \text{(100\% passes through)}$$
  - **Nyquist / period-2 "ping-pong" ($\omega = \pi \implies z = -1$, since $(-1)^t$ alternates sign):**
    $$H(-1) = \frac{(1 - \mu)(1 + 2\mu)}{1 + \mu} = \frac{0.05 \times 2.90}{1.95} \approx \mathbf{0.0744} \quad \text{(93\% cancels out!)}$$
    *(Heavy ball has $H_{\text{HB}}(-1) = \frac{1-\mu}{1+\mu} \approx 0.0256$; in real training, momentum energy is only **0.3%** of one gradient's energy.)*
- **DC group delay (ramp lag):**
  $$\tau_g(0) = \underbrace{\frac{\mu}{1-\mu}}_{\text{pole: } 19} - \underbrace{\mu}_{\text{zero: } 0.95} = \frac{\mu^2}{1-\mu} = \mathbf{18.05\text{ steps}}$$
- **White-noise gain ($\mathcal{H}_2$ norm):** $\|H\|_2^2 = (1-\mu^2)^2 + \frac{(1-\mu)^2 \mu^4}{1-\mu^2} \approx \mathbf{0.0304} \implies \|H\|_2 = \mathbf{0.174}$.

#### Why Error Feedback (EF) Works in the $z$-Domain ($\Sigma\Delta$ Noise Shaping)
- **Without EF:** Quantization noise $Q(z)$ enters $N(z)$ as $H(z)\,Q(z)$. Because $H(1) = 1$, **low-frequency quantization error passes at full gain** into the weights (which are themselves an integrator $\frac{1}{1 - z^{-1}}$!), producing a correlated random walk (autocorrelation time **$f \approx 28\text{–}30$**, accumulated variance **3.2–3.5×** one-step).
- **With EF:** Carrying the residual $\varepsilon_t$ forward makes the transmitted error $\varepsilon_{t-1} - \varepsilon_t \leftrightarrow (1 - z^{-1}) E(z)$, adding a **differentiator zero right at DC ($z = 1$)**:
  $$H_{\text{EF}}(z) = (1 - z^{-1})\,H(z), \qquad H_{\text{EF}}(1) = \mathbf{0}$$
  That DC zero cancels the weight integrator pole $\frac{1}{1 - z^{-1}}$! Quantization noise is shaped high-pass, cutting $\|H_{\text{EF}}\|_2^2$ from `0.0304` → `0.0123` (2.5×) and dropping $f$ from **`28 → 2.5`** (~8× less low-frequency error power).

*(Control-theory bonus for Part 1: Muon's fixed-length sign step in a quadratic valley is literally a **relay feedback loop**—ping-pong is relay chattering, and the boundary layer `sat(n/w)` is the textbook sliding-mode cure with Jury stability limit $0 < k < \frac{2(1+\mu)}{1+2\mu} = 1.345$ and deadbeat response $P(z)=z^2$ at $k=1$.)*

---

### Step 3: How Newton–Schulz Turns Gradient Error into Update Error $\delta O$

#### Intuition First: Normalizing a 2D Vector ($\vec{n} \mapsto \vec{n}/\|\vec{n}\|$)
Suppose $\vec{n} = (\sigma, 0)$ points along the $x$-axis with length $\sigma$. Add a small error $\vec{e} = (e_\parallel, e_\perp)$:
- **Parallel error ($e_\parallel$):** changes length ($\sigma + e_\parallel$), **not direction** → $\delta \hat{n}_\parallel \approx \mathbf{0}$.
- **Perpendicular error ($e_\perp$):** tilts the unit vector by angle $\delta \hat{n}_\perp \approx \mathbf{e_\perp / \sigma}$.
- **Punchline:** Huge $\sigma$ → error is divided by $\sigma$ (barely tilts). Tiny $\sigma$ → error is amplified by $1/\sigma$ (spins wildly).

#### Matrix Version: Polar Factor $N_t = U \Sigma V^\top \mapsto O_t = U V^\top$
Write a small error $\delta N$ in $N$'s singular basis as $E = U^\top (\delta N) V$. Then the first-order change in $O$ obeys the exact same $1/\sigma$ rule:
- **Diagonal entries ($E_{ii}$, scaling $\sigma_i$):**
  $$(\delta O)_{ii} = \mathbf{0} \quad \text{(singular-value magnitudes are discarded)}$$
- **Off-diagonal entries ($E_{ij}$, rotating direction $i$ into $j$):**
  $$(\delta O)_{ij} \approx \frac{E_{ij} - E_{ji}}{\sigma_i + \sigma_j} \qquad \Big(\text{and } \frac{E_{ij}}{\sigma_i} \text{ for extra columns } j > m\Big)$$

#### Why Sensitivity Is Inverted vs. Gradient Energy
Look at the denominator $\sigma_i + \sigma_j$:
- **Near Rank 1 ($\sigma_1$ huge):** Any error in rank 1's row or column ("L-shape") is divided by $\sigma_1 + \sigma_j \approx \sigma_1$ → **almost no effect on $O$**.
- **In the Bottom 70% ($\sigma_i, \sigma_j$ both tiny):** Errors are divided by tiny $\sigma_i + \sigma_j$ → **strongly amplified in $O$**.
- *(Caveat: 5-step Newton–Schulz first divides by $\|N\|_F$, giving rank 1 a small non-zero gain by rescaling $\|N\|_F$, so Scheme B directly measures each bin's $\mathrm{NS}_5$ gain $g_b$.)*

| Rank bin | Share of entries | Share of gradient energy $|G_X|^2$ | Measured $\mathrm{NS}_5$ relative gain | Share of update noise $d_{\text{noise}}^2$ |
|---|---:|---:|---:|---:|
| **Rank 1** | 0.1% | **72–76%** | **0.31–0.69** *(least sensitive)* | **< 1%** |
| **Bottom 70% (25–100%)** | 70% | **2–4%** | **2.2–13.8** *(most sensitive)* | **50–62%** |

### Speaking Script
> "From a control-theory view, Muon is a discrete-time lead-lag filter $H(z)$ followed by a matrix normalizer. Taking the $z$-transform of Nesterov momentum gives $H(z) = (1-\mu^2)\frac{z - \mu/(1+\mu)}{z - \mu}$: a slow low-pass pole at $0.95$ plus a phase-lead zero at $0.487$. At DC ($z=1$, the river), gain is $1.0$; at Nyquist ($z=-1$, ping-pong), gain drops to $0.074$, canceling 93% of the bounce. That also explains why Error Feedback is magic: EF injects a differentiator $(1 - z^{-1})$, putting a zero right at DC ($H_{\text{EF}}(1) = 0$) that cancels the weight integrator pole and shapes quantization error high-pass ($f$ drops from 28 to 2.5). Then Newton–Schulz acts like vector normalization: an error mixing singular directions $i$ and $j$ moves $O$ by $(E_{ij}-E_{ji})/(\sigma_i+\sigma_j)$. So rank 1—with 75% of gradient energy and huge $\sigma_1$—barely affects $O$, while the bottom 70% have tiny $\sigma$'s, only 2–4% of the energy, yet drive over half of the update noise—and carry the river."

---

## 5. Muon-Aware Cross-DC Gradient Codec (`B:1.4+EF`)

*Key message: Quantizing in the shared singular basis with gain-shaped, noise-capped bins plus Error Feedback reaches **1.42 bits/value (11.3× below `bf16`)** at only **+0.0023 train / +0.0039 val gap**.*

### Why Naive Compression Fails
- **Uniform quantization (Scheme E):** Sets one step $\propto \mathrm{rms}(G_X)$, which is dominated by rank 1 → wastes bits on the insensitive bounce and crushes the sensitive tail (**4.12 bits** offline at $e_O = 0.5\,d_{\text{noise}}$).
- **Temporal / ping-pong prediction:** Only cleans rank 1 → saves just `0.08–0.19` bits on top of Scheme B.
- **Low-rank / Dion:** Dion `r=1/4` + video coding reached `2.4–2.6` bits, but Dion itself trails full-rank Muon by `+0.108` val loss due to rank truncation.

### How `B:1.4+EF` Works
1. **Shared singular basis (zero extra sync):** Both DCs compute the exact same SVD of the causal proxy for $N_t$, namely $\hat{N}_t = \mu^2 M_{t-1} + (1-\mu^2)c_{t-1}\hat{G}_{t-1}$ (using the momentum $M_{t-1}$ before step $t$ and previous decoded global gradient $\hat{G}_{t-1}$; verified 0 bitwise mismatches).
2. **Gain-shaped, noise-capped quantization:** Transform local gradient $G_X$ into this basis and split into 8 L-shaped rank bins (by $\min(i, j)$). Set each bin's quantizer step $\propto 1/g_b$ (inversely proportional to measured $\mathrm{NS}_5$ gain), **capped at $\sqrt{12}\,\nu_b$** (the bin's own batch noise), using shared-seed subtractive dither + entropy coding.
3. **Error Feedback (`+EF`):** Each DC keeps an fp32 residual $\varepsilon \leftarrow A + \varepsilon - \hat{A}$, turning quantization error high-pass so momentum cancels it.

### In-Loop Training Results (0.8B, `GLOBAL_DP=2`, steps 501–1,000, baseline val `2.4311`)

| Codec | Bits/value | vs `bf16` | Train gap (901–1,000) | Val at 1,000 (gap) | Extra steps to bridge (train / val) | Low-freq power $e_O^2 \cdot f$ |
|---|---:|---:|---:|---|---|---:|
| **E:0.71** (uniform, no EF) | 2.33 | 6.9× | `+0.0254` *(701–800)* | — *(pred. `+0.033`)* | **~37–40** *(at 800)* / **~66–99** *(pred. at 1,000)* | `13.1` |
| **B:0.35** (Muon-aware, no EF) | 2.15 | 7.4× | `+0.0154` | `2.4478` (`+0.0167`) | **~31–42** / **~33–46 steps** | `6.3` |
| **B:1.4+EF** *(default)* | **1.42** | **11.3×** | **`+0.0023 ± 0.0002`** | **`2.4350` (`+0.0039`)** | **~5–6** / **~8–10 steps** | **`0.82`** |
| **B:0.7+EF** | 1.64 | 9.8× | `+0.0023` | `2.4343` (`+0.0032`) | **~5–6** / **~6–8 steps** | `0.53` |

*(Step equivalents use baseline `5566130`'s loss drop near step 1,000: `0.050/100 steps` over 851–1,000 gives the lower number; smooth local extrapolation `0.039/100 steps` at step 1,000 gives the upper number.)*

### Takeaways & Next Step
- **Right metric:** Loss gap tracks **low-frequency update-error power $e_O^2 \cdot f$**, not one-step $e_O/d_{\text{noise}}$ (no Newton–Schulz bias was found).
- **Both pieces matter:** Muon-aware shaping (**B vs E**) cuts the loss gap by **2.1×** at equal traffic; adding **EF** cuts $e_O^2 \cdot f$ by **7.7×** and the loss gap by **4×** while using 34% fewer bits (**1.42 bits/value**, ≈5–8 steps of training cost).
- **Next step:** Test `B:1.4+EF` on **35B-A3B MoE** (on the fixed base with base patch `0002` fixing the PP>1 double grad-sync bug), judged after ≥400–500 coded steps.

### Speaking Script
> "Putting this all together gives our Muon-aware cross-DC codec, `B:1.4+EF`. Both datacenters rotate their local gradient into the shared singular basis of the previous Nesterov state—zero extra communication—and quantize 8 rank bins with precision matched to each bin's Newton–Schulz sensitivity, capped at its batch noise. In training, we found there is no Newton–Schulz bias; the loss gap is governed by low-frequency error power $e_O^2 \cdot f$ integrated by momentum. Without error feedback, Scheme B beats uniform quantization by 2.1× in loss gap. Adding error feedback turns coding error high-pass so momentum filters it out, dropping $f$ from 28 to 2.5 and achieving **1.42 bits per value—11.3× compression vs bf16—with only a `+0.0023` train / `+0.0039` validation gap** (about 5–8 steps of training). Next, we'll validate `B:1.4+EF` on 35B MoE."

---

## Source Reports in This Workspace
- Full overview: [OVERVIEW_2026-12-08_to_14.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/OVERVIEW_2026-12-08_to_14.md)
- Ping-pong & control: [REPORT_PINGPONG.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/2026-12-07-muon-grad-video/REPORT_PINGPONG.md), [THEORY.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/2026-12-08-pingpong-scaling/THEORY.md), [RUNS.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/2026-12-08-pingpong-scaling/RUNS.md), [RESULTS.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/2026-12-09-muon-boundary-layer/RESULTS.md)
- SNR, MoE noise & river-valley consistency: [moe-pingpong-noise/README.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/2026-12-09-moe-pingpong-noise/README.md), [perbin-snr/README.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/2026-12-14-perbin-snr/README.md), [signal-consistency/README.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/2026-12-14-signal-consistency/README.md)
- Muon-aware codec: [xdc-gradient-codec/README.md](file:///home/yuyqin/ETH_Master_Study/Master%20Thesis/Megatron-Bridge-CSCS/analysis/2026-12-09-xdc-gradient-codec/README.md)
