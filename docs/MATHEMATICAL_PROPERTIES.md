# Mathematical properties of the implemented tracer model

These statements document the existing representation and solvers, not a general convergence theorem. Numerical evidence is in outputs/extended_evidence_v040.

# Appendix A. Mathematical properties and diagnostic interpretation

This appendix establishes properties of the stated mathematical representation and discretizations. The propositions concern admissibility, flux accounting and residual interpretation. They do not establish convergence of neural training, accuracy outside the tested domain, or exact conservation of the learned field. Floating-point and quadrature effects are evaluated separately in Section 3.5.

## A.1. Positive output and structural boundary conditions

Fix a physical configuration with positive transport coefficients and let e=clip(bx/a,10⁻⁵,0.02)>0 and E=exp(−1/e). Define A=1+E−2e(1−E) and B=1−E−E/e. The model uses the coordinate s and inlet factor g given by:

s(ξ)=[(1+E)ξ+e(exp(−ξ/e)−1)−e(exp(−(1−ξ)/e)−E)]/A;
g(ξ)=[1−exp(−ξ/e)−ξE/e]/B.

f=[2s−1, 2(s−aτ)−1, cos(πη), 2τ−1, a/5, bx/0.001, by];
q=g(ξ)Softplus(Nθ(f));   C=C*q, with C*=0.001 kg/m².

Proposition A1. For 0≤ξ≤1, B>0, A>0, 0≤g(ξ)≤1, g(0)=0, g(1)=1, g′(1)=0 and s′(0)=s′(1)=0. Consequently, for any finite neural weights, q=g(ξ)Softplus(Nθ) is nonnegative and satisfies the inlet, outlet and reflecting-wall conditions in exact arithmetic when the features have the stated form.

Proof. Writing z=1/e>0, the strict inequality exp(z)>1+z gives B=1−(1+z)exp(−z)>0. Direct differentiation gives the identities:

g′(ξ)=[exp(−ξ/e)−E]/(eB)≥0;
s′(ξ)=[1−exp(−ξ/e)][1−exp(−(1−ξ)/e)]/A.

The numerator of s′ is positive in the interior and zero at both ends. Its integral over [0,1] is A, so A>0. The endpoint values of g and its nonnegative derivative establish 0≤g≤1. Every longitudinal feature depends on ξ through s, while the inlet factor is the only additional ξ dependence. The chain rule therefore gives qξ(1)=g′(1)Softplus(Nθ)+g(1)Softplus′(Nθ)Nθ,s s′(1)=0. At ξ=0, g=0, so q=0. The only transverse feature is cos(πη); its derivative −πsin(πη) vanishes at η=0 and η=1, giving qη=0 on the walls. Softplus is positive for finite real inputs, which proves nonnegativity. This completes the proof.

The result applies for each fixed configuration, with e held constant when taking spatial derivatives. It does not require the initial condition or the PDE residual to vanish. It also does not imply monotonicity of q in space: the network output can vary along the reach despite monotonicity of g. Floating-point derivatives differ slightly from their exact-arithmetic values, as quantified in Table 10.

## A.2. Conservative explicit update and its positivity condition

Proposition A2. For the implemented upwind finite-volume scheme, u≥0, D≥0 and a nonnegative initial array, the bound Δt[u/Δx+D(3/Δx²+2/Δy²)]≤1 is sufficient for one-step nonnegativity. If outward boundary flux is accumulated with the same time step as the update, remaining mass plus accumulated export is constant in exact arithmetic.

Proof of nonnegativity. Let c=uΔt/Δx, rx=DΔt/Δx² and ry=DΔt/Δy². An interior cell has coefficient 1−c−2rx−2ry on its current value and nonnegative coefficients c+rx, rx, ry and ry on the upwind, downwind and transverse neighbours. At the inlet, the half-cell zero-density diffusive boundary changes the current-value coefficient to 1−c−3rx−2ry. At the outlet it is 1−c−rx−2ry. Reflecting walls reduce the transverse diagonal loss. The stated bound makes every current-value coefficient nonnegative, while all neighbour coefficients are nonnegative. Induction over steps preserves a nonnegative array. The implementation uses the stricter safety factor 0.8.

Cᵢⱼⁿ⁺¹=Cᵢⱼⁿ−Δt[(Jxᵢ₊½,ⱼ−Jxᵢ₋½,ⱼ)/Δx+(Jyᵢ,ⱼ₊½−Jyᵢ,ⱼ₋½)/Δy].

Proof of conservation. Multiply the update by ΔxΔy and sum over all cells. Every internal face appears twice with opposite signs. The lateral-wall fluxes vanish, leaving only the two longitudinal boundaries:

Mⁿ⁺¹−Mⁿ=−Δt Δy Σⱼ(Jx,out,j−Jx,in,j).

Defining exported mass by the sum of this same right-boundary-minus-left-boundary flux over internal steps gives Mⁿ+exportⁿ=M⁰. Upstream diffusion is included because Jx,in=−2DCfirst/Δx and therefore contributes positive outward export. The argument applies to the explicit reference update, not to neural predictions evaluated independently of that update. Floating-point summation leaves the small measured residuals reported in the numerical records.

A cell-Péclet limit for the centered reference controls its spatial operator, but it is not by itself an unconditional positivity guarantee for Crank–Nicolson time stepping. The centered reference is therefore assessed by analytical convergence, refinement, minimum-value and budget diagnostics rather than assigned the explicit scheme’s positivity guarantee.

## A.3. PDE residual and the open-system mass-budget error

Proposition A3. Let a sufficiently smooth approximation Cθ have residual R=∂tCθ+∇·Jθ, where Jθ=(uCθ−D∂xCθ,−D∂yCθ). If M₀ is the prescribed initial mass and all boundary fluxes are included, the continuous budget error satisfies:

Eθ(t)=Mθ(t)+∫₀ᵗ∮∂Ω Jθ·n ds dτ−M₀
       =[Mθ(0)−M₀]+∫₀ᵗ∫Ω R dx dy dτ.

Proof. Integrating the residual equation over the domain and applying the divergence theorem gives dMθ/dt+∮∂ΩJθ·n ds=∫ΩR. Integration in time yields the identity. The triangle inequality followed by Cauchy–Schwarz gives:

|Eθ(t)|≤|Mθ(0)−M₀|+√(t|Ω|) ‖R‖L²(Ω×[0,t]).

The bound separates initial-mass mismatch from integrated PDE error. The sampled training MSE is not a certified bound on the continuous residual norm, and the implemented budget diagnostic adds spatial and temporal quadrature error. A small collocation loss consequently cannot be substituted for a measured mass-budget check. Conversely, cancellation in the residual integral can yield a small global budget error even when local PDE errors remain appreciable.

The dimensionless residual r=qτ+a qξ−bx qξξ−by qηη obeys the same identity after scaling mass by C*LW and time by T. This explains why the differentiated integral-mass penalty and the pointwise PDE penalty are related but not interchangeable. Numerical mass-snapshot supervision is a third quantity: it penalizes discrepancy from a discretized teacher’s mass history.

## A.4. Analytical reference mode and discharge chain rule

For a longitudinal advection–diffusion equation with u>0 and D>0, let α=u/(2D). Substitution shows that the function below is an exact mode of the differential equation:

C(x,t)=exp(αx)sin(kx)exp[−(Dk²+u²/(4D))t].

The inlet value vanishes. The outlet condition Cx(L,t)=0 holds when k cos(kL)+αsin(kL)=0. The first positive root lies between π/(2L) and π/L. A transverse-constant field also satisfies the reflecting-wall conditions. The additional convergence audit uses u=0.2, D=0.5, L=10 and T=2, with cell averages of the analytic mode evaluated using six-point Gauss quadrature. Doubling the longitudinal grid provides the observed order p=log₂(errorₕ/errorₕ/₂).

For the prescribed wide-channel hydraulic path, h=(Qn/(W√S))^(3/5), u=Q/(Wh) and D=0.08uh. Holding W, n and S fixed gives h∝Q^(3/5), u∝Q^(2/5) and D∝Q. With m=Q/Q₀, differentiation gives:

dh/dm=(3/5)h/m;   du/dm=(2/5)u/m;   dD/dm=D/m;
dJ/dQ=(1/Q₀)dJ/dm.

The neural sensitivity includes these coefficient paths in its computational graph. The reported J=M(T)/M₀ uses a fixed prescribed initial mass, so the denominator has no discharge derivative. This analytic chain rule does not establish that the learned derivative equals the PDE-solution derivative; the seven-setting, three-seed comparison in Section 3.5 supplies that separate numerical assessment.

## A.5. Discrete training quadrature and numerical mass supervision

The dimensionless integral loss evaluates the following balance for each sampled configuration/time pair. An overbar denotes the arithmetic mean on the indicated quadrature grid:

Bθ=mean₆₄×₁₆(qτ)+a mean₁₆(q(1,η,τ))+bx mean₁₆(qξ(0,η,τ));
Lmass=meanpairs(Bθ²).

The plus sign on the inlet-gradient term accounts for outward upstream diffusive export. Outlet diffusive flux and both lateral fluxes vanish for the exact boundary construction. Adam uses four configuration/time pairs, each with 1,024 midpoint samples. Refinement evaluates six times for every one of the twelve configurations, giving 72 pairs and 73,728 spatial samples. These are training quadrature points, not additional observed concentration labels.

The mass-snapshot term instead computes the midpoint-averaged neural q at these refinement pairs and compares it with the upwind teacher’s integrated mass divided by C*LW. Each difference is divided by that configuration’s numerical initial mass in the same units before squaring and averaging. Thus Lmass assesses a differentiated balance, while Lsnapshot assesses agreement with a numerical mass history. Neither term rescales the field during inference. This distinction is the basis of the controlled two-factor experiment.

## Final manuscript notation

The final paper denotes the boundary-layer scale by epsilon and its exponential factor by kappa, the Adam ramp by rho, the pulse coordinate by zeta, and retained fraction by F. Flux remains the vector J. These are notation changes only; the implementation and identities above use their original variable names. The paper also separates Manning roughness n from the discrete time index and depth h from the mesh spacing.
