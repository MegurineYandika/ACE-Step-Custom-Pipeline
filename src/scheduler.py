"""Unified Order 1, Order 2, & Order 3 Flow-Matching ODE Solver Engine (Section 3).

Built natively around ACE-Step 1.5's Rectified Flow velocity field v_theta(x_t, t) over t in [1 -> 0]
preserving native timestep shifting:
    t_shifted = (shift * t) / (1 + (shift - 1) * t),   h_n = t_{n+1} - t_n < 0

All 8 Selectable Solvers across 3 Orders:
- Order 1 (Baseline):
  1. `euler`    (1 NFE/step): x_{n+1} = x_n + h_n * v_n
- Order 2:
  2. `heun`     (2 NFE/step): Explicit trapezoidal predictor-corrector (skip corrector at sigma_end = 0)
  3. `midpoint` (2 NFE/step): Explicit RK2 midpoint at t_n + h_n / 2
  4. `ralston`  (2 NFE/step): Minimum truncation error RK2 (1/4 k1 + 3/4 k2 at t_n + 2/3 h_n)
  5. `ab2`      (1 NFE/step): Variable-step Adams-Bashforth 2nd-order with r_n = h_n / h_{n-1},
                              bootstrapped at step n=0 using `ralston` to eliminate O(h^2) startup error
  6. `dpmpp_2m` (1 NFE/step): Deterministic Flow-Matching 2nd-order multistep data-prediction solver,
                              bootstrapped at step n=0 using `ralston` for full O(h^2) convergence
- Order 3:
  7. `rk3`      (3 NFE/step): Kutta's 3rd-order method: 1/6 h_n (k1 + 4 k2 + k3)
  8. `ab3`      (1 NFE/step): Variable-step 3rd-order Lagrange Adams-Bashforth over (v_n, v_{n-1}, v_{n-2})
                              and (h_n, h_{n-1}, h_{n-2}), bootstrapped at steps n=0, 1 using `rk3` (O(h^4) startup)

All solver state buffers remain strictly in `torch.bfloat16` on GPU and are freed immediately on exit.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger("acestep.scheduler")

VelocityFn = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


@dataclass(frozen=True)
class SolverSpec:
    name: str
    display_name: str
    order: int
    nominal_nfe_per_step: int
    nfe_label: str
    group: str
    description: str
    latex_formula: str = ""


SOLVER_REGISTRY: Dict[str, SolverSpec] = {
    # --- Order 1 ---
    "euler": SolverSpec(
        name="euler",
        display_name="[Order 1] Euler (Baseline, 1 NFE/step)",
        order=1,
        nominal_nfe_per_step=1,
        nfe_label="1 NFE/step",
        group="Order 1",
        description="Explicit 1st-order Euler step: x_{n+1} = x_n + h_n * v_n.",
        latex_formula=r"x_{n+1} = x_n + h_n \, v_\theta(x_n, t_n)",
    ),
    # --- Order 2 ---
    "heun": SolverSpec(
        name="heun",
        display_name="[Order 2] Heun RK2 (Trapezoidal Predictor-Corrector, 2 NFE/step)",
        order=2,
        nominal_nfe_per_step=2,
        nfe_label="2 NFE/step",
        group="Order 2",
        description="Explicit trapezoidal predictor-corrector (skips corrector at final t=0).",
        latex_formula=r"k_1 = v_\theta(x_n, t_n), \quad k_2 = v_\theta(x_n + h_n k_1, t_{n+1}), \quad x_{n+1} = x_n + \frac{h_n}{2}(k_1 + k_2)",
    ),
    "midpoint": SolverSpec(
        name="midpoint",
        display_name="[Order 2] Midpoint RK2 (Half-Step, 2 NFE/step)",
        order=2,
        nominal_nfe_per_step=2,
        nfe_label="2 NFE/step",
        group="Order 2",
        description="Explicit RK2 midpoint evaluation at t_n + 1/2 h_n.",
        latex_formula=r"k_1 = v_\theta(x_n, t_n), \quad k_2 = v_\theta\!\left(x_n + \frac{h_n}{2} k_1,\, t_n + \frac{h_n}{2}\right), \quad x_{n+1} = x_n + h_n k_2",
    ),
    "ralston": SolverSpec(
        name="ralston",
        display_name="[Order 2] Ralston RK2 (Min Truncation Error, 2 NFE/step)",
        order=2,
        nominal_nfe_per_step=2,
        nfe_label="2 NFE/step",
        group="Order 2",
        description="Minimum truncation error RK2: 1/4 k1 + 3/4 k2 evaluated at t_n + 2/3 h_n.",
        latex_formula=r"k_1 = v_\theta(x_n, t_n), \quad k_2 = v_\theta\!\left(x_n + \frac{2}{3} h_n k_1,\, t_n + \frac{2}{3} h_n\right), \quad x_{n+1} = x_n + h_n\!\left(\frac{1}{4} k_1 + \frac{3}{4} k_2\right)",
    ),
    "ab2": SolverSpec(
        name="ab2",
        display_name="[Order 2] Adams-Bashforth AB2 (Variable-Step Multistep, 1 NFE/step)",
        order=2,
        nominal_nfe_per_step=1,
        nfe_label="1 NFE/step (+1 startup)",
        group="Order 2",
        description="Variable-step AB2 with r_n = h_n / h_{n-1}, bootstrapped at n=0 using Ralston.",
        latex_formula=r"x_{n+1} = x_n + h_n \left[\left(1 + \frac{r_n}{2}\right) v_n - \frac{r_n}{2} v_{n-1}\right], \quad r_n = \frac{h_n}{h_{n-1}}",
    ),
    "dpmpp_2m": SolverSpec(
        name="dpmpp_2m",
        display_name="[Order 2] DPM-Solver++ 2M (Deterministic Multistep, 1 NFE/step)",
        order=2,
        nominal_nfe_per_step=1,
        nfe_label="1 NFE/step (+1 startup)",
        group="Order 2",
        description="Deterministic Flow-Matching DPM-Solver++ 2M, bootstrapped at n=0 using Ralston.",
        latex_formula=r"D_n = \left(1 + \frac{1}{2 r_n}\right) \hat{x}_{0,n} - \frac{1}{2 r_n} \hat{x}_{0,n-1}, \quad \hat{x}_{0,n} = x_n - t_n v_n",
    ),
    # --- Order 3 ---
    "rk3": SolverSpec(
        name="rk3",
        display_name="[Order 3] Kutta RK3 (Classical 3rd-Order, 3 NFE/step)",
        order=3,
        nominal_nfe_per_step=3,
        nfe_label="3 NFE/step",
        group="Order 3",
        description="Kutta's 3rd-order RK3: x_{n+1} = x_n + 1/6 h_n (k1 + 4 k2 + k3).",
        latex_formula=r"x_{n+1} = x_n + \frac{h_n}{6}(k_1 + 4 k_2 + k_3)",
    ),
    "ab3": SolverSpec(
        name="ab3",
        display_name="[Order 3] Adams-Bashforth AB3 (Variable-Step Multistep, 1 NFE/step)",
        order=3,
        nominal_nfe_per_step=1,
        nfe_label="1 NFE/step (+4 startup)",
        group="Order 3",
        description="Variable-step 3rd-order Lagrange AB3 over (v_n, v_{n-1}, v_{n-2}), bootstrapped at n=0,1 using RK3.",
        latex_formula=r"x_{n+1} = x_n + h_n \left(b_0 v_n + b_1 v_{n-1} + b_2 v_{n-2}\right) \quad \text{(Lagrange var-step }(h_n, h_{n-1}, h_{n-2})\text{)}",
    ),
    # --- Custom Hybrid Cross-Order Solvers ---
    "yandika_cross_orde": SolverSpec(
        name="yandika_cross_orde",
        display_name="[Hybrid O3->O1] Yandika Cross-Orde (PCE->Euler, Adaptive NFE)",
        order=3,
        nominal_nfe_per_step=3,
        nfe_label="3->1 NFE/step (PCE->Euler)",
        group="Custom Hybrid",
        description="Hybrid cosine-blend shifted schedule: 3-NFE PCE (0.40 v_p + 0.35 v_c + 0.25 v_e) for t > 0.28, switching to 1-NFE Euler for t <= 0.28.",
        latex_formula=r"x_{n+1} = \begin{cases} x_n + h_n(0.40\,v_p + 0.35\,v_c + 0.25\,v_e), & t_n > 0.28 \\ x_n + h_n\,v_\theta(x_n, t_n), & t_n \le 0.28 \end{cases}",
    ),
    "yandika_cross_orde_sde": SolverSpec(
        name="yandika_cross_orde_sde",
        display_name="[Hybrid SDE O3->O1] Yandika Cross-Orde SDE (PCE+g(t)->Euler)",
        order=3,
        nominal_nfe_per_step=3,
        nfe_label="3->1 NFE/step (PCE+SDE->Euler)",
        group="Custom Hybrid",
        description="Stochastic Yandika Cross-Orde with front-loaded isotropic noise envelope g(t) = eta*(27/4)*u*(1-u)^2 during PCE phase (t > 0.28), switching to deterministic Euler for t <= 0.28.",
        latex_formula=r"x_{n+1} = x_{n+1}^{\text{PCE}} + g(t_n)\sqrt{|h_n|}\,\varepsilon, \quad g(t) = \eta \frac{27}{4} u(1-u)^2, \; u = \operatorname{clip}\!\left(\frac{1-t}{0.72}, 0, 1\right)",
    ),
}

SUPPORTED_SOLVERS: Tuple[str, ...] = tuple(SOLVER_REGISTRY.keys())
ORDER_1_SOLVERS: Tuple[str, ...] = ("euler",)
ORDER_2_SOLVERS: Tuple[str, ...] = ("ab2", "dpmpp_2m", "heun", "midpoint", "ralston")
ORDER_3_SOLVERS: Tuple[str, ...] = ("ab3", "rk3", "yandika_cross_orde", "yandika_cross_orde_sde")
CUSTOM_HYBRID_SOLVERS: Tuple[str, ...] = ("yandika_cross_orde", "yandika_cross_orde_sde")
YANDIKA_PCE_THRESHOLD: float = 0.28
DEFAULT_YANDIKA_SDE_ETA: float = 0.10


def build_yandika_schedule_v15(
    num_inference_steps: int,
    shift: float = 3.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build hybrid linear+cosine non-uniform descending schedule [1.0 -> 0.0] with ACE-Step shift.

    Base schedule:
        u = linspace(1.0, 0.0, N + 1)
        t_base = 0.55 * u + 0.45 * (0.5 - 0.5 * cos(pi * u))
    Followed by native ACE-Step 1.5 Rectified Flow shift:
        t = (shift * t_base) / (1 + (shift - 1) * t_base)
    """
    if num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}")
    u = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float64)
    t = 0.55 * u + 0.45 * (0.5 - 0.5 * torch.cos(math.pi * u))
    if shift != 1.0:
        t = (float(shift) * t) / (1.0 + (float(shift) - 1.0) * t)
    t[0] = 1.0
    t[-1] = 0.0
    return t.to(dtype=dtype)


def estimate_yandika_nfe(num_inference_steps: int, shift: float = 3.0) -> int:
    """Return exact NFE count for `yandika_cross_orde` / `yandika_cross_orde_sde` at given steps & shift."""
    sched = build_yandika_schedule_v15(num_inference_steps, shift=shift, dtype=torch.float64).tolist()
    nfe = 0
    for i in range(num_inference_steps):
        t_curr = sched[i]
        t_next = sched[i + 1]
        if t_curr > YANDIKA_PCE_THRESHOLD and t_next > 1e-7:
            nfe += 3
        else:
            nfe += 1
    return nfe


def compute_steps_for_nfe_budget(solver_name: str, target_nfe: int, shift: float = 3.0) -> int:
    """Compute scheduler steps N so `solver_name` uses approximately `target_nfe` total NFEs.

    Enables fair Equal-NFE Compute Budget benchmarking across Order 1, Order 2, Order 3, & Hybrid solvers:
    - `euler`:                  NFE = N           -> N = target_nfe
    - `heun`:                   NFE = 2*N - 1     -> N = max(2, round((target_nfe + 1) / 2))
    - `midpoint`:               NFE = 2*N         -> N = max(2, round(target_nfe / 2))
    - `ralston`:                NFE = 2*N         -> N = max(2, round(target_nfe / 2))
    - `ab2`:                    NFE = N + 1       -> N = max(2, target_nfe - 1)
    - `dpmpp_2m`:               NFE = N + 1       -> N = max(2, target_nfe - 1)
    - `rk3`:                    NFE = 3*N         -> N = max(2, round(target_nfe / 3))
    - `ab3`:                    NFE = N + 4       -> N = max(3, target_nfe - 4)
    - `yandika_cross_orde*`:    Exact schedule scan minimizing |NFE(N) - target_nfe|
    """
    key = solver_name.lower().strip()
    budget = max(4, int(target_nfe))
    if key == "euler":
        return budget
    if key == "heun":
        return max(2, int(round((budget + 1) / 2.0)))
    if key in ("midpoint", "ralston"):
        return max(2, int(round(budget / 2.0)))
    if key in ("ab2", "dpmpp_2m"):
        return max(2, budget - 1)
    if key == "rk3":
        return max(2, int(round(budget / 3.0)))
    if key == "ab3":
        return max(3, budget - 4)
    if key in CUSTOM_HYBRID_SOLVERS:
        best_n = 2
        best_diff = 10**9
        for cand_n in range(2, max(6, budget + 2)):
            nfe = estimate_yandika_nfe(cand_n, shift=shift)
            diff = abs(nfe - budget)
            if diff < best_diff:
                best_diff = diff
                best_n = cand_n
            if nfe > budget + 3:
                break
        return best_n
    raise ValueError(f"Unknown solver '{solver_name}'")


def build_shifted_schedule_v15(
    num_inference_steps: int,
    shift: float = 3.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build ACE-Step 1.5's exact descending Rectified Flow timestep schedule t in [1.0 -> 0.0].

    Matches `modeling_acestep_v15_base.py` lines 1949-1952:
        t = linspace(1.0, 0.0, N + 1, dtype=dtype)
        if shift != 1.0: t = shift * t / (1 + (shift - 1) * t)
    Computes in `dtype` directly (float64 for analytical verification, bfloat16 for exact
    bit-level parity with upstream ACE-Step 1.5 inference).
    """
    if num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}")
    t = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=dtype)
    if shift != 1.0:
        t = (shift * t) / (1.0 + (shift - 1.0) * t)
    t[0] = 1.0
    t[-1] = 0.0
    return t


def compute_ab3_variable_weights(h_n: float, h_prev1: float, h_prev2: float) -> Tuple[float, float, float]:
    """Exact variable-step 3rd-order Adams-Bashforth Lagrange quadrature weights (w0, w1, w2).

    Integrates the quadratic interpolant through (t_n, v_n), (t_{n-1}, v_{n-1}), (t_{n-2}, v_{n-2})
    over [t_n, t_{n+1} = t_n + h_n]:
        x_{n+1} = x_n + w0 * v_n + w1 * v_{n-1} + w2 * v_{n-2}
    Reduces identically to h * (23/12, -16/12, 5/12) when h_n == h_prev1 == h_prev2.
    """
    u1 = -h_prev1
    u2 = -(h_prev1 + h_prev2)
    h2 = h_n * h_n
    h3 = h2 * h_n

    w0 = (h3 / 3.0 - (u1 + u2) * (h2 / 2.0) + u1 * u2 * h_n) / (u1 * u2)
    w1 = (h3 / 3.0 - u2 * (h2 / 2.0)) / (u1 * (u1 - u2))
    w2 = (h3 / 3.0 - u1 * (h2 / 2.0)) / (u2 * (u2 - u1))
    return w0, w1, w2


@dataclass
class IntegrationResult:
    latents: torch.Tensor
    solver_name: str
    solver_order: int
    scheduler_steps: int
    total_nfe: int


class FlowMatchingODESampler:
    """Unified Order 1, 2, & 3 Flow-Matching ODE Integrator with strict bf16 GPU buffers."""

    def __init__(
        self,
        solver_name: str = "euler",
        shift: float = 3.0,
        time_scale: float = 1.0,
        buffer_dtype: torch.dtype = torch.bfloat16,
        eta: float = DEFAULT_YANDIKA_SDE_ETA,
        sde_seed: Optional[int] = None,
    ):
        key = solver_name.lower().strip()
        if key not in SOLVER_REGISTRY:
            raise ValueError(f"Unsupported solver '{solver_name}'. Valid: {SUPPORTED_SOLVERS}")
        self.spec = SOLVER_REGISTRY[key]
        self.solver_name = key
        self.shift = float(shift)
        self.time_scale = float(time_scale)
        self.buffer_dtype = buffer_dtype
        self.eta = max(0.0, float(eta))
        self.sde_seed = int(sde_seed) if sde_seed is not None else None
        self._sde_generator: Optional[torch.Generator] = None

        # Ephemeral GPU bf16 multistep history buffers (strictly freed via clear_buffers())
        self._v_hist: List[torch.Tensor] = []
        self._h_hist: List[float] = []
        self._prev_x0_pred: Optional[torch.Tensor] = None
        self._prev_t: Optional[float] = None
        self.nfe_count: int = 0
        self._last_v_norm: Optional[float] = None
        self._track_v_norm: bool = False

    @property
    def order(self) -> int:
        return self.spec.order

    def clear_buffers(self) -> None:
        """Immediately free all cached multistep GPU state tensors."""
        self._v_hist.clear()
        self._h_hist.clear()
        self._prev_x0_pred = None
        self._prev_t = None

    def _eval_v(self, velocity_fn: VelocityFn, x: torch.Tensor, t_val: float, step_idx: int) -> torch.Tensor:
        # Match x.dtype strictly (torch.bfloat16 on CUDA inference, torch.float64 for analytical verification)
        t_tensor = torch.tensor(float(t_val) * float(self.time_scale), dtype=x.dtype, device=x.device)
        v = velocity_fn(x, t_tensor, step_idx)
        if v.shape != x.shape:
            raise RuntimeError(
                f"ODE solver '{self.solver_name}' velocity shape mismatch: "
                f"expected {tuple(x.shape)}, got {tuple(v.shape)}"
            )
        if v.dtype != x.dtype:
            v = v.to(dtype=x.dtype)
        self.nfe_count += 1
        if self._track_v_norm:
            try:
                self._last_v_norm = float(v.detach().float().norm().item())
            except Exception:
                self._last_v_norm = None
        return v

    def _ralston_substep(
        self,
        x: torch.Tensor,
        t_curr: float,
        h_n: float,
        velocity_fn: VelocityFn,
        step_idx: int,
        k1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute Ralston RK2 step strictly in `x.dtype` (zero fp32 promotion); returns (x_next, k1)."""
        if k1 is None:
            k1 = self._eval_v(velocity_fn, x, t_curr, step_idx)
        c2 = 2.0 / 3.0
        t2 = float(t_curr + c2 * h_n)
        x2 = x + (c2 * h_n) * k1
        k2 = self._eval_v(velocity_fn, x2, t2, step_idx)
        x_next = x + (0.25 * h_n) * k1 + (0.75 * h_n) * k2
        del x2, k2
        return x_next, k1

    def _rk3_substep(
        self,
        x: torch.Tensor,
        t_curr: float,
        h_n: float,
        velocity_fn: VelocityFn,
        step_idx: int,
        k1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute Kutta's 3rd-order RK3 step strictly in `x.dtype` (zero fp32 promotion); returns (x_next, k1)."""
        if k1 is None:
            k1 = self._eval_v(velocity_fn, x, t_curr, step_idx)
        t2 = float(t_curr + 0.5 * h_n)
        x2 = x + (0.5 * h_n) * k1
        k2 = self._eval_v(velocity_fn, x2, t2, step_idx)

        t3 = float(t_curr + h_n)
        x3 = x - h_n * k1 + (2.0 * h_n) * k2
        k3 = self._eval_v(velocity_fn, x3, t3, step_idx)

        h_sixth = h_n / 6.0
        x_next = x + h_sixth * (k1 + 4.0 * k2 + k3)
        del x2, x3, k2, k3
        return x_next, k1

    def step_single(
        self,
        x: torch.Tensor,
        t_curr: float,
        t_next: float,
        velocity_fn: VelocityFn,
        step_idx: int,
    ) -> torch.Tensor:
        """Advance latent x from t_curr to t_next (h_n = t_next - t_curr < 0) without fp32 promotion."""
        h_n = float(t_next - t_curr)
        t_curr_f = float(t_curr)
        t_next_f = float(t_next)

        # --- ORDER 1: Explicit Euler ---
        if self.solver_name == "euler":
            v1 = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
            dt_t = torch.tensor(t_curr_f - t_next_f, dtype=x.dtype, device=x.device)
            return x - v1 * dt_t

        # --- ORDER 2: Explicit Trapezoidal Heun RK2 (skip corrector at final t_next == 0) ---
        if self.solver_name == "heun":
            k1 = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
            x_pred = x + h_n * k1
            if t_next_f <= 1e-7:
                del k1
                return x_pred
            k2 = self._eval_v(velocity_fn, x_pred, t_next_f, step_idx)
            out = x + (0.5 * h_n) * (k1 + k2)
            del k1, k2, x_pred
            return out

        # --- ORDER 2: Explicit Midpoint RK2 ---
        if self.solver_name == "midpoint":
            k1 = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
            x_mid = x + (0.5 * h_n) * k1
            del k1
            k2 = self._eval_v(velocity_fn, x_mid, float(t_curr_f + 0.5 * h_n), step_idx)
            out = x + h_n * k2
            del k2, x_mid
            return out

        # --- ORDER 2: Minimum-Truncation-Error Ralston RK2 ---
        if self.solver_name == "ralston":
            x_next, k1 = self._ralston_substep(x, t_curr_f, h_n, velocity_fn, step_idx)
            del k1
            return x_next

        # --- ORDER 2: Variable-Step Adams-Bashforth AB2 (Ralston startup at n=0) ---
        if self.solver_name == "ab2":
            if len(self._v_hist) == 0:
                x_next, v0 = self._ralston_substep(x, t_curr_f, h_n, velocity_fn, step_idx)
                self._v_hist = [v0.detach()]
                self._h_hist = [h_n]
                return x_next

            v_n = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
            v_prev = self._v_hist[-1]
            r_n = float(h_n / self._h_hist[-1])
            w_curr = float(h_n * (1.0 + 0.5 * r_n))
            w_prev = float(-h_n * (0.5 * r_n))
            x_next = x + w_curr * v_n + w_prev * v_prev
            self._v_hist = [v_n.detach()]
            self._h_hist = [h_n]
            return x_next

        # --- ORDER 2: Deterministic Flow-Matching DPM-Solver++ 2M (Ralston startup at n=0) ---
        if self.solver_name == "dpmpp_2m":
            if self._prev_x0_pred is None or self._prev_t is None:
                v0 = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
                x0_0 = (x - t_curr_f * v0).detach()
                x_next, _ = self._ralston_substep(x, t_curr_f, h_n, velocity_fn, step_idx, k1=v0)
                self._prev_x0_pred = x0_0
                self._prev_t = t_curr_f
                del v0
                return x_next

            v_n = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
            x0_n = x - t_curr_f * v_n

            dt_prev = float(t_curr_f - self._prev_t)
            t_mid = float(0.5 * (t_curr_f + self._prev_t))
            corr_weight = float(-(h_n * h_n) / (2.0 * max(t_mid, 1e-8) * dt_prev))
            x_next = x + h_n * v_n + corr_weight * (x0_n - self._prev_x0_pred)

            self._prev_x0_pred = x0_n.detach()
            self._prev_t = t_curr_f
            return x_next

        # --- ORDER 3: Classical Kutta RK3 ---
        if self.solver_name == "rk3":
            x_next, k1 = self._rk3_substep(x, t_curr_f, h_n, velocity_fn, step_idx)
            del k1
            return x_next

        # --- ORDER 3: Variable-Step Adams-Bashforth AB3 (RK3 startup at n=0, 1) ---
        if self.solver_name == "ab3":
            if len(self._v_hist) < 2:
                x_next, v_k = self._rk3_substep(x, t_curr_f, h_n, velocity_fn, step_idx)
                self._v_hist.append(v_k.detach())
                self._h_hist.append(h_n)
                return x_next

            v_n = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
            v_nm1 = self._v_hist[-1]
            v_nm2 = self._v_hist[-2]
            w0, w1, w2 = compute_ab3_variable_weights(h_n, self._h_hist[-1], self._h_hist[-2])
            x_next = x + float(w0) * v_n + float(w1) * v_nm1 + float(w2) * v_nm2

            self._v_hist = [v_nm1, v_n.detach()]
            self._h_hist = [self._h_hist[-1], h_n]
            return x_next

        # --- CUSTOM HYBRID: Yandika Cross-Orde (PCE 3-NFE -> Euler 1-NFE) & SDE Variant ---
        if self.solver_name in CUSTOM_HYBRID_SOLVERS:
            if t_curr_f > YANDIKA_PCE_THRESHOLD and t_next_f > 1e-7:
                # 1. Predictor
                v_pred = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
                x_pred = x + h_n * v_pred
                # 2. Corrector
                v_corr = self._eval_v(velocity_fn, x_pred, t_next_f, step_idx)
                x_corr = x + (0.5 * h_n) * (v_pred + v_corr)
                del x_pred
                # 3. Evaluator
                v_eval = self._eval_v(velocity_fn, x_corr, t_next_f, step_idx)
                del x_corr
                x_next = x + h_n * (0.40 * v_pred + 0.35 * v_corr + 0.25 * v_eval)
                del v_pred, v_corr, v_eval

                # Optional front-loaded isotropic SDE noise envelope for continuous audio latents
                if self.solver_name == "yandika_cross_orde_sde" and self.eta > 0.0:
                    u_g = min(1.0, max(0.0, (1.0 - t_curr_f) / (1.0 - YANDIKA_PCE_THRESHOLD)))
                    g_t = self.eta * 6.75 * u_g * ((1.0 - u_g) ** 2)
                    if g_t > 1e-8:
                        if self._sde_generator is not None:
                            eps = torch.randn(
                                x.shape,
                                generator=self._sde_generator,
                                device=x.device,
                                dtype=x.dtype,
                            )
                        else:
                            eps = torch.randn_like(x)
                        x_next = x_next + float(g_t * math.sqrt(abs(h_n))) * eps
                        del eps
                return x_next

            # Low-noise refinement phase (t_curr <= 0.28 or final step to t=0): 1-NFE Euler
            v_eul = self._eval_v(velocity_fn, x, t_curr_f, step_idx)
            x_next = x + h_n * v_eul
            del v_eul
            return x_next

        raise RuntimeError(f"Unhandled solver: {self.solver_name}")

    @torch.inference_mode()
    def integrate(
        self,
        latents: torch.Tensor,
        velocity_fn: VelocityFn,
        num_inference_steps: int,
        repaint_clean_src: Optional[torch.Tensor] = None,
        repaint_mask: Optional[torch.Tensor] = None,
        repaint_noise: Optional[torch.Tensor] = None,
        repaint_injection_ratio: float = 0.5,
        repaint_crossfade_frames: int = 10,
        custom_schedule: Optional[torch.Tensor] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        step_telemetry_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> IntegrationResult:
        """Execute full deterministic Flow-Matching ODE integration & immediately free GPU buffers.

        When `custom_schedule` is provided (e.g. truncated SDEdit Remix schedule `t_start -> 0.0`),
        integrates strictly along `custom_schedule` (`len(custom_schedule) - 1` steps).
        """
        self.clear_buffers()
        self.nfe_count = 0
        self._last_v_norm = None
        self._track_v_norm = step_telemetry_callback is not None
        if self.solver_name == "yandika_cross_orde_sde" and self.sde_seed is not None:
            gen = torch.Generator(device=latents.device)
            gen.manual_seed(int(self.sde_seed) % (2**32))
            self._sde_generator = gen
        else:
            self._sde_generator = None

        if custom_schedule is not None:
            if custom_schedule.ndim != 1 or custom_schedule.numel() < 2:
                raise ValueError(f"custom_schedule must be 1D with >= 2 timestamps, got shape {tuple(custom_schedule.shape)}")
            t_list: List[float] = custom_schedule.detach().to(dtype=latents.dtype).cpu().tolist()
            active_steps = len(t_list) - 1
        else:
            # Build schedule in exact `latents.dtype` (bfloat16 on CUDA for 0.000000 parity with
            # upstream `modeling_acestep_v15_base.py`, float64 for analytical convergence tests).
            if self.solver_name in CUSTOM_HYBRID_SOLVERS:
                schedule = build_yandika_schedule_v15(
                    num_inference_steps=num_inference_steps,
                    shift=self.shift,
                    device=latents.device,
                    dtype=latents.dtype,
                )
            else:
                schedule = build_shifted_schedule_v15(
                    num_inference_steps=num_inference_steps,
                    shift=self.shift,
                    device=latents.device,
                    dtype=latents.dtype,
                )
            t_list = schedule.detach().cpu().tolist()
            del schedule
            active_steps = num_inference_steps

        is_repaint = repaint_clean_src is not None and repaint_mask is not None and repaint_noise is not None
        injection_cutoff = int(round(repaint_injection_ratio * active_steps))

        expected_shape = tuple(latents.shape)
        expected_dtype = latents.dtype
        x = latents
        try:
            for step_idx in range(active_steps):
                t_curr = t_list[step_idx]
                t_next = t_list[step_idx + 1]

                x = self.step_single(x, t_curr, t_next, velocity_fn, step_idx)
                if tuple(x.shape) != expected_shape:
                    raise RuntimeError(
                        f"ODE solver '{self.solver_name}' altered latent shape at step {step_idx}: "
                        f"expected {expected_shape}, got {tuple(x.shape)}"
                    )
                if x.dtype != expected_dtype:
                    raise RuntimeError(
                        f"ODE solver '{self.solver_name}' promoted dtype at step {step_idx}: "
                        f"expected {expected_dtype}, got {x.dtype}"
                    )

                if is_repaint and step_idx < injection_cutoff:
                    t_next_f = float(t_next)
                    zt_src = t_next_f * repaint_noise + (1.0 - t_next_f) * repaint_clean_src
                    m = repaint_mask.unsqueeze(-1).expand_as(x)
                    x = torch.where(m, x, zt_src)

                if progress_callback is not None:
                    progress_callback(step_idx + 1, active_steps)
                if step_telemetry_callback is not None:
                    is_hybrid = self.solver_name in CUSTOM_HYBRID_SOLVERS
                    is_pce = is_hybrid and float(t_curr) > YANDIKA_PCE_THRESHOLD and float(t_next) > 1e-7
                    g_val = 0.0
                    if self.solver_name == "yandika_cross_orde_sde" and is_pce and self.eta > 0.0:
                        u_g = min(1.0, max(0.0, (1.0 - float(t_curr)) / (1.0 - YANDIKA_PCE_THRESHOLD)))
                        g_val = float(self.eta * 6.75 * u_g * ((1.0 - u_g) ** 2))
                    try:
                        x_rms = float(x.detach().float().pow(2).mean().sqrt().item())
                    except Exception:
                        x_rms = 0.0
                    step_telemetry_callback({
                        "stage": "dit_step",
                        "solver": self.solver_name,
                        "step": step_idx + 1,
                        "total_steps": active_steps,
                        "t_curr": round(float(t_curr), 5),
                        "t_next": round(float(t_next), 5),
                        "nfe": int(self.nfe_count),
                        "phase": ("PCE" if is_pce else "Euler") if is_hybrid else f"O{self.order}",
                        "g_t": round(g_val, 5),
                        "v_norm": round(float(self._last_v_norm or 0.0), 4),
                        "x_rms": round(x_rms, 4),
                    })

            if is_repaint and repaint_crossfade_frames > 0:
                x = self._blend_repaint_boundaries(x, repaint_clean_src, repaint_mask, repaint_crossfade_frames)
        finally:
            self._track_v_norm = False
            self.clear_buffers()

        if tuple(x.shape) != expected_shape or x.dtype != expected_dtype:
            raise RuntimeError(
                f"ODE solver '{self.solver_name}' output contract violation: "
                f"expected ({expected_shape}, {expected_dtype}), got ({tuple(x.shape)}, {x.dtype})"
            )

        return IntegrationResult(
            latents=x,
            solver_name=self.solver_name,
            solver_order=self.order,
            scheduler_steps=active_steps,
            total_nfe=self.nfe_count,
        )

    @staticmethod
    def _blend_repaint_boundaries(
        x_gen: torch.Tensor,
        clean_src: torch.Tensor,
        mask: torch.Tensor,
        cf_frames: int,
    ) -> torch.Tensor:
        soft = mask.to(device=x_gen.device, dtype=x_gen.dtype).clone()
        B, T = mask.shape
        for b in range(B):
            row = mask[b]
            if row.all() or not row.any():
                continue
            idx = torch.nonzero(row, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            left, right = int(idx[0].item()), int(idx[-1].item()) + 1
            fs = max(left - cf_frames, 0)
            if left - fs > 0:
                soft[b, fs:left] = torch.linspace(0.0, 1.0, left - fs + 2, device=soft.device, dtype=soft.dtype)[1:-1]
            fe = min(right + cf_frames, T)
            if fe - right > 0:
                soft[b, right:fe] = torch.linspace(1.0, 0.0, fe - right + 2, device=soft.device, dtype=soft.dtype)[1:-1]
        m = soft.unsqueeze(-1).expand_as(x_gen)
        return m * x_gen + (1.0 - m) * clean_src.to(dtype=x_gen.dtype)
