# Submission Portal Metadata & Declarations (ScholarOne / PaperPlaza / Editorial Manager)

---

## 1. Manuscript Metadata

- **Full Title**:
  `Formal Certification of Port-Hamiltonian Neural Contraction Controllers Across Physical and Biological Systems`
- **Short Running Title** (`<= 50` characters):
  `Certified Port-Hamiltonian Contraction Control` *(46 chars)*
- **Article Type**: Regular Paper
- **Primary Target Venue**: *IEEE Transactions on Automatic Control* (*IEEE TAC*)
- **Co-Primary / Alternate Top Venues**: *Automatica* (Elsevier), *IEEE Transactions on Control Systems Technology* (*IEEE TCST*)
- **Manuscript Length**: 13 double-column `IEEEtran` pages (within 12–14 page *IEEE TAC* Regular Paper standard length; `0.00 pt` Overfull `\hbox` and `0` severe underfulls)
- **GitHub Public Repository**: `https://github.com/dashitongzhi/PH-CCM`

---

## 2. Plain-Text Abstracts (Portal Copy-Paste Ready)

### Option A: Compact Abstract (`<= 200` Words, Preferred for *IEEE TAC* / *Automatica* Portals)

> Copy-paste verbatim into strict 200-word portal boxes (~185 words):

Learning-based nonlinear controllers achieve millisecond closed-loop inference yet lack formal incremental stability guarantees under plant mismatch and disturbances, whereas classical control contraction metrics fail to scale beyond low dimensions. We present PH-CCM, a unified synthesis and certification framework co-learning a strictly passive, mu_H-strongly convex log-cosh Port-Hamiltonian neural plant with exact zero-equilibrium preservation, an energy-aligned bounded-condition Riemannian contraction metric, and spectral-norm-constrained differential feedback projected onto per-module L2 balls. Spectral normalization, ball projection, and shared-variance block-diagonal priors establish three guarantees: (1) an explicit delta-ISS tracking envelope under plant mismatch, reference defect, and disturbances; (2) a computable second-order Weyl Lipschitz contraction ball; and (3) a width-decoupled PAC-Bayes violation bound over N=1,000,000 held-out states. Evaluated under noisy finite identification and strict IEEE FP32 precision on an NVIDIA A100 across a quadrotor with elastic payload (n=8), IEEE 39-bus grid (n=30), 2D viscous Burgers PDE (n=64 to n=256), and six-gene network (n=6), PH-CCM certifies 1.80%-3.91% bounds across all five seeds vs. 15.24%-100.00% for unconstrained Standard-CCM, achieves 12.89% certification at n=256 under scaled budgets, reduces quadrotor RMSE by 78.9% vs. Neural-Lyapunov, and runs up to 10.4x faster than NMPC.

### Option B: Standard ScholarOne Abstract (`<= 250` Words)

> Matches the `manuscript/main.tex` Abstract (~245 words):

Learning-based nonlinear controllers achieve fast closed-loop inference on high-dimensional physical and biological systems, yet lack global incremental stability guarantees under unmodeled disturbances and parametric plant mismatch. Conversely, classical control contraction metrics (CCMs) rely on exact analytical models or sum-of-squares polynomials that fail to scale beyond low dimensions. We present PH-CCM, a unified synthesis and certification framework that jointly learns a strictly passive Port-Hamiltonian neural plant f_theta(x) = (J_theta(x) - R_theta(x)) grad H_theta(x) with exact zero-equilibrium preservation, a bounded-condition Riemannian contraction metric W_phi(x), and a spectral-norm-regularized differential feedback law K_psi(x) aligned with the energy Hessian grad^2 H_theta(x). Spectral normalization, per-module L2-ball projection, and block-diagonal prior regularization establish three formal guarantees: (1) an explicit delta-input-to-state stability (delta-ISS) tracking bound under parametric mismatch Delta_m, reference defect Delta_ref, and disturbance amplitude w_bar, (2) a deterministic second-order Weyl Lipschitz ball certificate from layerwise spectral-norm products, and (3) a non-vacuous PAC-Bayes contraction generalization bound over N=1,000,000 held-out states. Evaluated across ten random seeds on an under-actuated quadrotor with an elastic suspended payload (n=8), the 10-generator IEEE 39-bus power grid (n=30), a 2D viscous Burgers fluid-thermal PDE (n=64, extending to n=256), and a nonlinear gene regulatory network (n=6), PH-CCM certifies PAC-Bayes violation bounds of 1.93% to 3.62% on seed 0 (and 1.80% to 3.91% across five independent seeds) at 1-delta=0.99, compared with 14.25% to 100.00% for unconstrained Standard-CCM, while achieving a 12.89% non-vacuous certificate at n=256 under scaled identification budgets, reducing quadrotor RMSE by 78.9% vs. Neural-Lyapunov, and running up to 10.4x faster than NMPC.

---

## 3. Keywords / IEEE Index Terms & Suggested Technical Committees

- **Index Terms**:
  `Port-Hamiltonian systems, control contraction metrics, incremental input-to-state stability, PAC-Bayes generalization, spectral normalization, certified neural control.`
- **Suggested *IEEE TAC* / *IEEE CSS* Keywords & Committees**:
  - Nonlinear Systems and Control
  - Lyapunov Methods / Contraction Theory
  - Machine Learning in Control / Certified Neural Control
  - Passivity-Based and Port-Hamiltonian Control
  - Power Systems & Aerospace / PDE Control Applications

---

## 4. Standard Compliance Declarations (Copy-Paste Ready)

- **Data and Code Availability Statement**:
  > All numerical benchmarks use deterministic open-source dynamical plant simulators (Planar Quadrotor with Elastic Suspended Payload, Kron-reduced IEEE 39-Bus Power Grid, 2D Viscous Burgers Fluid–Thermal PDE, and Hill-Kinetics Biological Gene Regulatory Network) implemented inside the repository. Complete PyTorch source code, strict IEEE FP32 verification scripts, Colab A100 reproduction notebooks, and raw CSV/NPZ result archives are publicly released under the MIT license at `https://github.com/dashitongzhi/PH-CCM`.
- **Declaration of Competing Interest**:
  > The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.
- **Funding Statement**:
  > `[TODO(PERSONAL_INFO): Insert grant agency and grant number, OR state "This research received no specific external grant from funding agencies in the public, commercial, or not-for-profit sectors."]`
- **CRediT Authorship Contribution Statement** *(for Elsevier / multi-author submissions)*:
  > **[TODO(PERSONAL_INFO): Author 1 Name]**: Conceptualization, Methodology, Software, Validation, Formal analysis, Writing – original draft, Visualization. *(Add co-authors' Supervision / Funding acquisition / Writing – review & editing roles if applicable.)*

---

## 5. Elsevier *Automatica* Backup Kit (`Highlights <= 85` Characters Each)

1. `Strictly convex log-cosh Port-Hamiltonian neural plant enforces f(0)=0 by design.` *(82 chars)*
2. `Energy-aligned bounded Riemannian metrics yield explicit delta-ISS error bounds.` *(80 chars)*
3. `Second-order Weyl Lipschitz and width-free PAC-Bayes verify up to 256 states.` *(77 chars)*
4. `All 20 five-seed A100 audits certify <4% risk (1.80%-3.91%) across four domains.` *(81 chars)*
5. `Quadrotor RMSE drops 78.9% vs Neural-Lyapunov and runs 10.4x faster than NMPC.` *(79 chars)*
