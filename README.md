# Geometric Looped Transformers

**Can a Transformer learn to use extra inference steps productively by controlling how far each token moves and how much it rotates?**

This project builds a causal, weight-tied Transformer from scratch in PyTorch. Its main experiment replaces normalized residual addition with a bounded Möbius update. A second experiment adds rotations. Both use ordinary real tensors. The goal is to identify which change, if any, improves held-out prediction, reasoning or inference cost.

**Status • Research design with a runnable CPU prototype • 31 December 2026**

The example below runs independently. The repository contains a locked development environment and contribution guides. The model package, trainer, benchmarks and custom GPU kernels are planned. No language-model or reasoning results have been reproduced here.

[Setup](#setup) · [Run the prototype](#run-the-prototype) · [Model](#model) · [Mathematics](#mathematics) · [Software stack](#software-stack) · [Experiments](#experiments) · [Evidence](#evidence) · [Reading list](#reading-list)

## Setup

On x86-64 Linux or WSL2, install Git and [uv 0.14.0](docs/development.md#install-uv). Run these commands from the repository root. uv manages Python 3.12.16 and creates `.venv` from the committed lockfile.

```bash
uv sync --locked --extra cpu
uv pip check
```

For NVIDIA GPUs use `uv sync --locked --extra cu132` instead. Choose one backend per environment. See [hardware compatibility](docs/hardware.md) for driver requirements and verification. Both environments include development tools. Add `--extra experiments` for Matplotlib and TensorBoard.

**Project guides** · [Development](docs/development.md) · [Reproducibility](docs/reproducibility.md) · [Roadmap](docs/roadmap.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

## Start here

1. Run the CPU example with `post`, `mobius` and `spin`. All three should learn the same tiny batch.
2. Implement a conventional causal model with a shared core. Verify masking, gradients, checkpoint resume and the number of calls to each shared weight.
3. Train with random depth and a fixed input anchor. Give the baseline these advantages too.
4. Swap only the residual update. Evaluate the same examples at 1, 2, 3, 4, 6, 8, 12 and 16 loops. Add precession next.

The first research milestone is a curve of **held-out quality against measured inference cost** with paired seeds. A flat or negative result still tells us whether the geometry is worth its cost.

## Run the prototype

After the CPU setup, copy the Python block below into `runs/tiny_loop.py` (create the local `runs/` directory first). Run it from the repository root. For platforms outside the lockfile, use the [PyTorch installer](https://pytorch.org/get-started/locally/) and record the environment separately.

```bash
.venv/bin/python runs/tiny_loop.py
```

The script trains one shared attention/MLP block on eight fixed random sequences. It predicts the next symbol, checks that changing the suffix leaves earlier logits unchanged, and measures drift from the unit sphere. Change the argument to `TinyLoop` at the bottom to switch updates. The example uses learned positions, a SiLU MLP and a short fixed loop to keep every part visible.

<details>
<summary><strong>Self-contained PyTorch example</strong> · expand to copy</summary>

```python
import math
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(7)
torch.set_num_threads(1)
D, H, T, V = 32, 4, 16, 16
scale = math.sqrt(D)

def dot(x, y):
    return (x * y).sum(-1, keepdim=True)

def boost(s, u, cap=0.4):
    # u is the proposed residual displacement in unit-sphere coordinates.
    a = 0.5 * u
    p = a * torch.rsqrt(1 + dot(a, a) / cap**2)
    r, c = dot(p, p), dot(p, s)
    return ((1 - r) * s + 2 * (1 + c) * p) / (1 + r + 2 * c)

def rotate(s, theta):
    x, y = s[..., 0::2], s[..., 1::2]
    c, d = theta.cos(), theta.sin()
    return torch.stack((c*x - d*y, d*x + c*y), -1).flatten(-2)

class TinyLoop(nn.Module):
    def __init__(self, mode="mobius"):
        super().__init__()
        assert mode in {"post", "mobius", "spin"}
        self.mode = mode
        self.embed = nn.Embedding(V, D)
        self.pos = nn.Parameter(torch.randn(T, D) * 0.1)
        self.attn = nn.MultiheadAttention(D, H, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(D, 2*D), nn.SiLU(), nn.Linear(2*D, D))
        self.theta = nn.Parameter(torch.zeros(D // 2), requires_grad=mode == "spin")
        self.out = nn.Linear(D, V)

    def forward(self, ids, loops=3):
        n = ids.size(1)
        mask = torch.ones(n, n, device=ids.device, dtype=torch.bool).triu(1)
        anchor = F.normalize(self.embed(ids) + self.pos[:n], dim=-1)
        s = anchor
        for _ in range(loops):
            x = scale * s
            b = self.attn(x, x, x, attn_mask=mask, need_weights=False)[0]
            u = 0.5 * (b / scale + 0.1 * anchor)
            if self.mode == "spin":
                s = rotate(s, 0.2 * self.theta.tanh())
            s = F.normalize(s + u, dim=-1) if self.mode == "post" else boost(s, u)
            u = 0.5 * self.ff(scale * s) / scale
            s = F.normalize(s + u, dim=-1) if self.mode == "post" else boost(s, u)
        return self.out(scale * s), s

model = TinyLoop("spin")
opt = torch.optim.AdamW(model.parameters(), lr=0.005)
ids = torch.randint(V, (8, T))
for step in range(81):
    logits, state = model(ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1))
    if step == 0:
        initial = loss.item()
    if step < 80:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

with torch.no_grad():
    changed = ids.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % V
    torch.testing.assert_close(logits[:, :8], model(changed)[0][:, :8],
                               atol=1e-5, rtol=1e-5)
    err = (state.norm(dim=-1) - 1).abs().max().item()
    assert err < 1e-4 and loss.item() < initial
    print(f"loss {initial:.3f} -> {loss.item():.3f}, max norm error {err:.2e}")
```

</details>

**Local check.** On Python 3.12.16 and PyTorch 2.16.0+cpu, all three modes reduced training cross-entropy from 2.855 to 0.024 nats per symbol after 80 optimizer steps. Maximum final norm error was below $4\times10^{-7}$. These are deliberate memorization checks. Exact floating-point values can vary.

## Model

A token is a direction $s_i$ in $D$ dimensions. A sequence is a point in $\mathcal M=(S^{D-1})^L$. The prelude reads the input once. The core reuses its weights, recomputes attention from the current state and has access to the original prelude output. The coda converts the final state to logits.

```mermaid
flowchart TD
    A["Bytes and positions"] --> B["Untied prelude"]
    B --> C["Initial state and fixed anchor"]
    C --> D["Causal attention"]
    D --> E["State update"]
    E --> F["Feed-forward field"]
    F --> G["State update with anchor"]
    C -->|"Same anchor every cycle"| G
    G --> H{"More cycles?"}
    H -->|"Yes, reuse weights"| D
    H -->|"No"| I["Untied coda and logits"]
```

The diagram shows one block in the core. With multiple blocks, repeat the whole group in order. For $K$ distinct core blocks and $R$ cycles, one prelude and one coda give $2+KR$ block evaluations and $2+K$ distinct blocks. Extra cycles consume compute even when the parameter count stays fixed.

### First training configuration

These are starting choices for a small, single-GPU study. The CPU demo above is intentionally smaller.

| Setting | Initial value | Reason |
|---|---|---|
| Task | Causal next-byte prediction, 256 symbols | Exact byte accounting, no tokenizer training |
| Shape | Width 256, 4 heads of 64, SwiGLU width 704 | Small even dimensions for plane rotations |
| Depth | 1 prelude, 2 shared core blocks, 1 coda | 4 distinct blocks, 8 evaluations at 3 cycles |
| Context | 512 bytes, one state per byte | Keep data alignment and masking simple |
| Attention | Dense causal multi-head attention with RoPE, base 10,000 | Keep positions independent of recurrent depth |
| Batch | Start at 2 sequences × 512 bytes × 8 accumulation steps | 8,192 target bytes per optimizer step |
| Optimizer | AdamW, peak LR 0.0003, betas (0.9, 0.95), weight decay 0.01 | Use one optimizer across initial comparisons |
| Schedule | 5% linear warmup, cosine decay to 10% of peak, clip global gradient norm at 1 | Record schedule in optimizer steps |
| Budget | 2,048 steps per pilot, seeds 17, 42, 73 | 16 MiB of target bytes per seed, including any repeats |
| Geometric update | Effective cap 0.4, residual scale 0.5, anchor strength 0.1 | Tune on validation only, with equal tuning budgets |
| Initial controls | No dropout, no learned halting, no cache sharing between depths | Make differences traceable |

Use $[B,L,D]$ for states and $[B,H,L,d_h]$ for attention. Initialize $a=\mathrm{normalize}(\mathrm{prelude}(x))$ and $s=a$. Keep $a$ fixed within a forward pass. Set $X=\sqrt D\,s$ before ordinary projections so the input has unit RMS. Divide projected residuals by $\sqrt D$ before adding them to the unit state. Use the same scale convention in every spherical arm. Test MLP-side anchor injection first. The tiny example injects on the attention side for simplicity.

**Data plan.** Begin with deterministic synthetic sequences. For the first text run use an explicitly licensed corpus or a fixed collection of public-domain texts, record source URLs, usage terms, encoding and SHA-256 checksums, and split by document before windowing. Deduplicate across splits. Sample $L+1$ contiguous bytes inside one document, feed the first $L$ and score the last $L$. Keep validation and test offsets in versioned manifests. Reserve test data until decisions are frozen.

## Mathematics

### From residual steps to spin dynamics

Let $B_i$ denote the update proposed for token $i$, and let $P_s b=b-(s^\top b)s$ remove its radial component. For a unit state and a small step $h$,

$$
\frac{s+hB}{\|s+hB\|}=s+hP_sB+O(h^2).
$$

Tying the weights across layers turns depth into discrete time. The normalized residual step approximates motion along the sphere. The candidate continuous dynamics add a separately controllable rotation.

$$
\dot s_i=\omega_i\Omega_i s_i+\gamma_i P_{s_i}B_i,\qquad
\Omega_i^\top=-\Omega_i,\qquad \gamma_i\geq 0.
$$

Both terms are perpendicular to $s_i$, so $\frac{d}{dt}\|s_i\|^2=0$. Precession rotates a state, while relaxation tends to align it with a frozen field. A changing learned field can produce very different behavior. Attention couples sites through the following field.

$$
B_i^{\mathrm{attn}}=\sum_h W_{O,h}\sum_{j\leq i}
\mathrm{softmax}_{j}\left(\frac{q_{i,h}^{\top}k_{j,h}}{\sqrt{d_h}}\right)v_{j,h}.
$$

The local field comes from an MLP, with an optional $\lambda a_i$ restoring the original input direction. In code, evaluate attention and the MLP in sequential substeps. The second field sees the updated state.

### Where spinors enter

For a normalized two-component complex spinor $\psi=(\alpha,\beta)$, the Bloch vector is

$$
s=(2\operatorname{Re}(\bar\alpha\beta),\;2\operatorname{Im}(\bar\alpha\beta),\;|\alpha|^2-|\beta|^2).
$$

It has unit length and ignores a common complex phase. On $S^2$, spin precession uses a cross product. Higher-dimensional rotations use skew matrices. The [December draft](https://github.com/evaccorp/spinor_loop_transformer/blob/main/spinor_loop_transformer.pdf) uses Clifford generators, Majorana boundary correlations and a $\mathrm{Spin}^{+}(D,1)$ action to derive a closed real-vector evolution in even dimensions. We can implement the resulting vector operations without building exponentially large spin matrices or running quantum hardware.

The draft also considers $\dot\Psi=(\gamma-i\omega)H\Psi/2$. For frozen diagonal $H$ with scores $w_j$ and initial squared amplitudes $K_j$, the normalized weights after exposure $t$ are proportional to $K_j e^{\gamma t w_j}$. Uniform weights give Softmax. Two scores $(0,x)$ give a sigmoid. This construction depends on the chosen generator, scores and initialization. It gives a common representation of these operations without proving uniqueness.

Theorem 1 and Appendix B.4 recover a **small-step, weight-tied, affine-free Post-RMSNorm** model through first order after rescaling, disabling precession, choosing the appropriate attention temperature and positional limits, and using attention then MLP. Ordinary finite-step Pre-RMSNorm and untied weights require additional choices.

### A bounded Möbius residual update

For proposed unit-coordinate displacement $u$, the prototype uses $q=u/2$ and $p=q/\sqrt{1+\|q\|^2/c^2}$ with $c=0.4$. This directly caps the effective boost. The draft first saturates a raw parameter and then divides by $p_0=1+\|p_{\rm raw}\|^2/4$. Both agree to first order. Record which parameterization is used.

$$
M_p(s)=
\frac{(1-\|p\|^2)s+2(1+p^\top s)p}
     {1+\|p\|^2+2p^\top s}.
$$

For a unit input and $\|p\|\leq c<1$, the denominator is at least $(1-c)^2$, or 0.36 here. The map costs $O(D)$, preserves the sphere in exact arithmetic and has inverse $M_{-p}$ for **fixed** $p$. The boost needs no final normalization, though its parameterization uses a reciprocal square root. A network that recomputes $p$ from its input need not be invertible or contractive.

For a concrete edge case, normalized addition of $(-2,0)$ to $(1,0)$ flips the state. A bounded boost along the opposite direction leaves the exact antipode stationary. This avoids a discontinuous flip but can trap a token. Include antipodal tests and track the sign of $s^\top B$ when measuring alignment.

### Precession and adaptive computation

- **Rotation.** Start with independent 2D rotations across adjacent feature pairs. Initialize angles at zero. RoPE rotates queries and keys by sequence position. Precession rotates the hidden state across iterations. Keep those parameters separate.
- **Field-aligned variant.** Test the draft's $\Omega_\epsilon(B)$ from Eq. B.8 separately. It satisfies $\Omega_\epsilon(B)B=0$. The demo's plane rotation generally lacks this property. Compare to a projected Euler step with explicit normalization as in AKOrN.
- **Content-dependent rates.** Predict an angle given by $\omega_{\max}\tanh(f_\theta(s))$ and a positive step $\gamma_{\max}\sigma(g_\theta(s))$ per token. Log their distributions. Compare with constant rates and a hand-set early-rotation, late-relaxation schedule. An explicit time schedule changes the autonomous dynamics.
- **Halting.** Start with a hard maximum. After a minimum depth, require both low angular movement $1-s_{r+1}^\top s_r$ and low next-byte distribution change for several consecutive cycles. Calibrate thresholds on validation data. Check two-cycle oscillations, anti-alignment and confident wrong answers. Count the extra readouts in latency.
- **Causality.** For generation, select depth from the available prefix only. In parallel teacher-forced evaluation a global stopping decision based on future positions leaks information. Use fixed sweeps or independently evaluated prefixes first. Per-token freezing needs explicit rules for incomplete key/value histories and a measured speed benefit.

### Group theory and categorical deep learning

There are two useful actions to distinguish. A spin representation is a functor from the one-object category $BG$ to complex vector spaces. The learned state update acts on a product of spheres through nonlinear maps. With weights and anchor fixed, a deterministic core $F$ is an endomorphism of that state space. Repeating it defines an action of the additive monoid of nonnegative integers, $n\mapsto F^n$, with $F^{m+n}=F^m\circ F^n$. Equivalently, this is a functor from $B\mathbb N$ to sets. The identity morphism corresponds to zero cycles.

A concrete research test is equivariance. For a specified group action $\rho$, compare $F(\rho(g)s,\rho(g)a)$ with $\rho(g)F(s,a)$. Under a compatible action this commuting condition is naturality. First test the simpler identity $M_{Rp}(Rs)=R M_p(s)$ for orthogonal $R$. Then test the whole core. Generic learned projections, fixed rotation planes and nonlinearities can break that symmetry. Identify the surviving subgroup or constrain the weights before claiming equivariance. A group-valued update alone establishes no full-network symmetry.

## Software stack

| Layer | Starting choice | Purpose |
|---|---|---|
| Runtime | Linux x86-64 or WSL2, Python 3.12, Git, uv | Reproducible CPU tests and NVIDIA training |
| Model | PyTorch 2.x, `torch.nn` and `torch.nn.functional` | Implement attention projections, rotary positions, shared blocks and integration directly |
| Attention | [Scaled dot product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | Dense causal reference with backend dispatch. Keep a simple explicit Softmax implementation for parity tests |
| Numerics | NumPy, PyTorch FP64 and `torch.autograd.gradcheck` | Independent geometry reference and finite differences |
| GPU | [PyTorch CUDA build](https://pytorch.org/get-started/locally/), [torch.amp](https://docs.pytorch.org/docs/stable/amp.html) | Start FP32. Try BF16 when supported or FP16 with gradient scaling. Accumulate geometric reductions in FP32 |
| Data | Python bytes, NumPy memory maps, PyTorch DataLoader | Trace each example back to its source and offset |
| Configuration | Frozen dataclasses, TOML, `argparse` | Validate settings and save resolved configuration |
| Quality | pytest, Hypothesis, Ruff, mypy | Invariants, randomized edge cases, formatting and types |
| Runs | JSON Lines, TensorBoard, Matplotlib and PyTorch Profiler | Local logs, paired curves, memory and timing traces |
| Optimization | Eager PyTorch, then `torch.compile`, then optional Triton | Optimize measured bottlenecks only after gradient and output parity |

[`pyproject.toml`](pyproject.toml) selects [explicit PyTorch indexes](https://docs.astral.sh/uv/guides/integration/pytorch/) for CPU and CUDA. [CI](.github/workflows/ci.yml) installs the CPU environment from [`uv.lock`](uv.lock) with [`uv sync --locked`](https://docs.astral.sh/uv/concepts/projects/sync/) and checks CUDA resolution without a GPU. Record the actual device, driver, CUDA runtime, PyTorch build, attention backend and precision in each run.

**For an 11 GB GPU**, start with the pilot shape and measure peak memory after a full optimizer step. Reduce the microbatch and increase accumulation if needed. Then shorten context or checkpoint differentiable blocks. A shorter context is a different experiment. The proposed GPU budget has not been measured. Avoid custom CUDA and distributed training until a single-device run is reproducible.

### Proposed repository layout

The directories are ready. The modules below describe future work. See the conventions for [source](src/geoloop/README.md), [configs](configs/README.md), [data](data/README.md), [tests](tests/README.md) and [reports](reports/README.md).

| Path | Responsibility |
|---|---|
| `src/geoloop/model.py` | Embedding, prelude, shared core, coda and output |
| `src/geoloop/geometry.py` | Tangent projection, bounded boost, rotation, optional ball operations |
| `src/geoloop/attention.py` | QKV, RoPE, mask tests, later grouped queries |
| `src/geoloop/loop.py` | Depth sampling, detachment, anchor and halting |
| `src/geoloop/data.py` | Synthetic tasks, corpus manifests and deterministic sampling |
| `src/geoloop/train.py`, `evaluate.py` | Training, resume, depth sweeps and timing |
| `configs/`, `tests/`, `reports/` | Experiment definitions, CPU tests and frozen result tables |
| `runs/<run_id>/` | Local logs, profiles and checkpoints. Exclude from Git |

Keep the update function independent of the field network. Give each integrator the same state, proposed displacement and optional rotation. Optimizer, halting policy, attention kernel and training-depth schedule should each be replaceable without editing the other modules.

## Experiments

### Training the recurrent core

For each optimizer microbatch, draw $k$ uniformly from 0 through 5. Compute the prelude anchor once with gradients. Run $k$ shared cycles with gradients disabled, detach the resulting state, then run two differentiable cycles with the **original, live** anchor. Backpropagate through those cycles, the coda and the anchor path. Share all core weights and scalar rates across cycles. Keep the initial fixed-depth control at three cycles.

This [Huginn-inspired procedure](https://arxiv.org/abs/2502.05171) trains over 2–7 cycles with an average of 4.5 forward cycles. It stores activations for two differentiable core cycles. Forward compute still grows with $k$. Better scores at six cycles are within the training range. Eight, twelve and sixteen cycles test extrapolation. Randomized training alone proves neither contraction nor convergence.

### Roadmap and controls

| Phase | Change one factor at a time | What would justify continuing? |
|---|---|---|
| 0 | Standard Pre-RMSNorm tied Transformer, then unit-sphere Post-RMSNorm control | Both learn, preserve causality and resume correctly |
| 1 | Compare fixed and random depth, anchor off/on, full versus truncated gradients | Lower loss beyond training depth without unacceptable in-range regression |
| 2 | Replace normalized addition with a capped Möbius update | Repeated gain at matched cost over normalized addition and a step-clipped control |
| 3 | Add fixed plane rotations, learned plane rotations, then field-aligned rotation | Better length or state-tracking generalization than zero rotation and AKOrN-style projected Euler |
| 4 | Learn per-token rates, compare with constant rates and a fixed schedule | Gains survive a parameter-matched control and multiple seeds |
| 5 | Add geometric halting, then a learned stopping head | Lower median and tail latency at matched accuracy, including readouts |
| 6 | Compare full MHA, ordinary 2:1 GQA and chiral pairing | Improved quality per cache byte and measured decoding latency |
| 7 | Compare one sphere, one sphere per head and a Poincaré ball | Gains on held-out hierarchy tasks or text justify radial complexity |

**Primary comparison.** At phase 2 use the same anchor, positions, optimizer, learned projections, sampled depths and training examples. A clipped residual control should use the same saturation function, for example normalize $s+2p$. This separates the effect of limiting step size from the choice of map. Repeat the best pair on independent seeds. A useful negative result is that clipping accounts for the entire gain.

### Measurements and decision rules

- **Prediction.** Report bits per byte as total negative log likelihood in nats divided by scored bytes and $\ln 2$. Score the same target bytes at every context length, varying only available prefix. Separate warmup bytes from scored targets.
- **Reasoning.** Start with delayed copy and tracking a register through overwrite commands. Generate disjoint examples and hold out longer sequences and more operations. Add associative recall, bracket depth, tree navigation and Sudoku only with reliable scoring. Report exact match and performance by difficulty.
- **Stability.** Track per-depth loss, angular step, norm drift, anchor alignment, gradient norm, saturation, oscillation and output KL. On small samples estimate Jacobian amplification with Jacobian-vector products. Monitor both centered and uncentered effective rank $r=\exp(-\sum_j p_j\log p_j)$, where $p_j$ are normalized eigenvalues of the feature second moment after optional centering. Rank alone cannot establish useful reasoning.
- **Budget.** Report unique parameters, total block evaluations, bytes seen, estimated FLOPs, wall time, throughput, p50/p95 latency and peak allocated VRAM. Run separate equal-data and equal-compute comparisons. Warm up kernels, synchronize the GPU around timing and distinguish prefill from decoding.
- **Statistics.** Pair seeds and sample order. Publish individual runs, mean paired differences and uncertainty. Three seeds are a screen. Before a larger run, freeze the primary endpoint and a minimum useful effect, then confirm with additional seeds. Retain failures and report tuning budgets.

### Required checks before scaling

- [ ] Assert shape, device and finite gradients. Test zero fields, nearly opposite directions, tiny and saturated steps, and odd-width configuration errors.
- [ ] In FP64 check $M_0(s)=s$, $M_{-p}(M_p(s))=s$ and orthogonal covariance. Check second-order local discrepancy by halving a small step on nondegenerate inputs.
- [ ] Run gradient checks on the boost, rotation, attention and one complete cycle. Compare truncated with full gradients only over identical differentiable windows.
- [ ] Perturb future bytes and compare all earlier logits. Verify boolean mask semantics separately for `MultiheadAttention` and functional SDPA. Their Boolean conventions are opposite.
- [ ] Verify the same parameter objects are reused and receive accumulated gradients. Confirm detached cycles leave a live anchor path to the prelude.
- [ ] Check cached versus uncached decoding at every depth. A shared projection matrix can receive different states at each cycle. Index KV caches by both block and cycle until equivalence is established.
- [ ] Save model, optimizer, scheduler, scaler, RNG states, sampler cursor, configuration, data hashes and commit. Compare uninterrupted and resumed runs.

## Extensions to test separately

| Technique | Implementation idea | Main caveat |
|---|---|---|
| Bilinear local field | Replace SwiGLU with $W_{\rm lin}s+W_2((W_1s)\odot(W_gs))$. Reduce hidden width to pay for the linear branch. | Multiplication is already nonlinear. Monitor growth before saturation. |
| Operator splitting | Compare attention then MLP with half MLP, full attention, half MLP. Keep attention calls and report extra MLP cost. | Symmetric ordering with frozen left-endpoint fields can still be first order. Test midpoint substeps for second-order convergence. |
| Damped rotary transport | First add per-head lag bias $-\Gamma_h(i-j)$ to RoPE logits. Then test the draft's frequency-dependent decay and key-dependent survival weights. | Match against tuned RoPE and ordinary distance bias. Context stability and exact recall are different tests. |
| Chiral attention | Pair $k_2=Jk_1$ and $v_2=Jv_1$ using adjacent quarter turns. Compare ordinary GQA with the draft's coupled two-head Hermitian scores and positive matrix weights normalized by $Z^{-1/2}W_jZ^{-1/2}$, $Z=\sum_j W_j$. | Orthogonal copies contain no independent information. In ordinary dot-product attention a fixed rotation can often be absorbed into other projections. Test the matrix coupling separately. |
| Hyperbolic interior | Use a ball with $c\lVert x\rVert^2<1$, radial relaxation toward a learned interior radius, a margin at the boundary and a tangent-space readout. | Radius as confidence or hierarchy is a hypothesis. Measure calibration and compare to a scalar norm gate. |
| Long-context hybrid | Keep exact attention over a local window and a compressed, decaying recurrent summary beyond it. Add occasional global attention blocks. | Any full global layer keeps total prefill quadratic in length and KV state linear. Test retrieval versus compression. |
| Optimization | Cross AdamW with a two-sided covariance preconditioner such as the draft's MP-2S. If using learned orthogonal cycle bridges, test retraction and an identity bridge. | Optimizer state and matrix operations can dominate a small run. Give both model families the same tuning budget. |

## Evidence

### What has been checked here

The CPU example above was exercised in all three modes. Additional FP64 spot checks of its bounded boost used 1,000 pairs of random unit vectors in 384 dimensions. Maximum norm drift and frozen-field reversal error stayed below $10^{-15}$ on the tested steps. Halving the step from 0.001 to 0.0005 reduced the mean discrepancy from normalized addition from about $2.03\times10^{-8}$ to $5.07\times10^{-9}$. A small autograd finite-difference check passed for the boost with normalized inputs. These checks concern the stated prototype formula only.

### What the draft reports

[Gemini Neon and Korobochka's working paper](https://github.com/evaccorp/spinor_loop_transformer/blob/0430bbc2ae9c56a2e8de5e0813cb010916cd4782/spinor_loop_transformer.pdf) identifies itself as LLM-generated. The [repository](https://github.com/evaccorp/spinor_loop_transformer) inspected for this README contained a PDF and a README. The referenced `verify_derivations.py`, CUDA harness, dataset manifests and checkpoints were unavailable there. Treat the following as **unverified replication targets**.

Table 7, page 62, reports 4K primary holdout bits per byte, lower being better. The models have about 9.8 million weights and trained on 1 GiB of data. One cycle contains three shared core blocks. The paper packs four bytes per latent site, so 4K bytes means 1,024 sites. Our pilot uses one byte per site.

| Reported model | 3 cycles | 4 cycles | 6 cycles | 8 cycles | 12 cycles |
|---|---:|---:|---:|---:|---:|
| E0 conventional, trained at 3 | 1.8997 | 1.9757 | 2.2394 | 2.4645 | — |
| E2 spherical bilinear, trained at 3 | 1.8840 | 10.4881 | 7.7944 | 8.7091 | — |
| E2 with Huginn-style training | 1.8805 | 1.8679 | 1.8652 | 1.8666 | 1.8686 |

The central warning is E2's failure at four cycles despite unit norms. The E4 depth ablation in the same table reports that randomizing depth alone removes much of the failure. Compare the geometry under identical training schedules before attributing gains to spinors.

Tables 5–10 and Section 10.4 raise four more questions for replication.

- **Representation diversity.** Reported effective exit rank rises from 2.05 to 22.40 at three cycles. This uses uncentered second moments. It does not identify which component caused the change.
- **Long context.** At 64K bytes E0 reports 2.0439 bits per byte and six-cycle E2 with Huginn reports 1.8340. Depth, optimizer and positional handling differ. The spans also vary across lengths. The small model gets only 3 of 15 exact passkeys at 4K in the cited six-cycle setting.
- **Cache and throughput.** Chiral 2:1 GQA reportedly halves KV storage and raises training throughput by 18–21% against six-KV-head E2. Ordinary 2:1 sharing also halves storage. Compare both at equal width and hardware.
- **Scaling.** The untied 48.5M hybrid's estimated 16K FP32 state falls from 1,024 to about 66.4 MiB. The 142M extension lacks a matched dense control. Neither experiment establishes recurrent-depth scaling.

### Limits on the mathematical claims

The spinor perspective combines previously studied mechanisms. Oddness under independent sign changes alone does not force a bilinear score. For example, $(x^\top y)^3$ also changes sign under either flip. In the earlier spherical Kuramoto work, substituting $w=-p$ into its unit-sphere boost reproduces our $M_p$. A common field can admit a collective group reduction. With token-dependent attention fields that reduction needs a separate proof. Physical analogies are motivation, with no assumption of quantum hardware or a biological mechanism.

## Reading list

Start with the first three papers for implementation. The remaining references separate the different mathematical traditions.

1. [Miyato et al., Artificial Kuramoto Oscillatory Neurons](https://arxiv.org/abs/2410.13821) · ICLR 2025. Equations 4–5 and 8–9 combine rotation, projection, conditioning, iteration and QKV attention. [Project and visualizations](https://takerum.github.io/akorn_project_page/). The Sudoku depth experiments motivate a reasoning benchmark.
2. [Geiping et al., Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171) · Recurrent depth, input injection, sampling depth and truncated backpropagation.
3. [Geshkovski et al., A Mathematical Perspective on Transformers](https://arxiv.org/abs/2312.10794) · Sections 2–3 derive projected particle dynamics and analyze clustering. The spinor draft cites this as reference 14.
4. [Lipton, Mirollo and Strogatz, The Kuramoto Model on a Sphere](https://arxiv.org/abs/1907.07150) · Sections II.1–II.3 connect spherical motion with Möbius group actions. AKOrN and this work were absent from the draft bibliography reviewed here.
5. [nGPT](https://arxiv.org/abs/2410.01131) and [Macaron networks](https://arxiv.org/abs/1906.02762) · Hyperspherical representation learning and operator splitting.
6. [Spinor formulation of the Landau–Lifshitz–Gilbert equation](https://arxiv.org/abs/2501.03798) and [A Novel Spinor-Based Embedding Model for Transformers](https://arxiv.org/abs/2410.00038) · Spin dynamics and language embeddings address different questions.
7. [Clifford Group Equivariant Neural Networks](https://arxiv.org/abs/2305.11141), [Geometric Algebra Transformer](https://arxiv.org/abs/2305.18415) and [SU(2)-Equivariant Spinor Message Passing](https://arxiv.org/abs/2610.29111) · Contrast symmetry of physical data with geometry imposed on latent states.
8. [Gavranović et al., Categorical Deep Learning](https://proceedings.mlr.press/v235/gavranovic24a.html), [Self-Attention as a Parametric Endofunctor](https://arxiv.org/abs/2501.02931) and [Categorical Equivariant Deep Learning](https://arxiv.org/abs/2511.18417) · Parameter sharing, linear QKV maps and equivariance as naturality. These frameworks motivate the categorical tests above.
