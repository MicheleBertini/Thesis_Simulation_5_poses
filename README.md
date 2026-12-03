# Pose Graph Estimation on SE(2)

**Statistical estimation, uncertainty quantification and gauge invariance for disconnected camera pose graphs.**

This repository contains a numerical experiment developed as part of my Master's thesis in Mathematical Engineering (Statistical Learning) at Politecnico di Milano:

> *Analytical estimation of the error on the absolute measure of position of a system of cameras*

## Overview

Estimating the absolute poses of a network of cameras from noisy relative measurements is a nonlinear statistical estimation problem. When only relative measurements are available, absolute reference frames cannot be uniquely identified without additional constraints.

This project investigates that ambiguity in a synthetic planar setting, modelling poses as elements of the Special Euclidean group $SE(2)$. It compares two approaches to uncertainty quantification: fixing reference poses (anchored estimation) and removing unobservable gauge directions (quotient-space analysis).

The main objective is to study the relationship between empirical estimation uncertainty and a Fisher-information-based Cramér–Rao bound (CRB) through Monte Carlo simulations.

## Key Features

- Lie group operations: exponential and logarithmic maps, inverse transformations and adjoint representation on $SE(2)$.
- Sparse, directed measurement graph with two disconnected components.
- Heteroscedastic Gaussian noise in the Lie algebra $\mathfrak{se}(2)$, with edge-specific covariance matrices.
- Weighted nonlinear least-squares estimation (MLE formulation) using L-BFGS-B.
- Numerical right Jacobian and Fisher information matrix evaluated at the ground truth.
- Spectral analysis of unobservable directions and gauge freedom.
- Anchored and quotient-space covariance analysis using the Moore–Penrose pseudoinverse.
- Reproducible Monte Carlo experiments and diagnostic visualisations.

## Mathematical Framework

### Measurement Model

Each pose $T_i \in SE(2)$ is represented by a homogeneous transformation:

$$
T_i = \begin{pmatrix}
R(\theta_i) & t_i \\
0 & 1
\end{pmatrix}.
$$

For each directed edge $(i,j)$, the experiment generates $m$ independent noisy relative measurements:

$$
H_{ij}^{(k)} =
\exp(\widehat{\xi_{ij}^{(k)}})\,T_iT_j^{-1},
\qquad
\xi_{ij}^{(k)} \sim \mathcal{N}(0,\Sigma_{ij}).
$$

The edge covariance $\Sigma_{ij}$ is diagonal, positive definite and varies across edges. The information weight is defined as:

$$
\Omega_{ij}=\Sigma_{ij}^{-1}.
$$

### Pose Estimation

The residual is defined as:

```math
r_{ij}^{(k)}(T) = \log\left(H_{ij}^{(k)} T_j T_i^{-1}\right)
```

The implemented estimator minimises the weighted log-residual objective:

$$
\widehat T = \arg\min_T
\frac{1}{2}
\sum_{(i,j)\in E}
\sum_{k=1}^{m}
(r_{ij}^{(k)})^\top
\Omega_{ij}
r_{ij}^{(k)}.
$$

The optimisation is performed using the L-BFGS-B algorithm provided by SciPy.

### Gauge Freedom and Fisher Information

Relative measurements are invariant under a common right multiplication

$$
T_i\mapsto T_iG_c
$$

within each connected component $c$. Consequently, the graph has three unobservable degrees of freedom per component.

The script constructs the local information matrix for one measurement per edge using residual Jacobians evaluated at the noise-free configuration:

$$
F_1 =
\sum_{(i,j)\in E}
J_{ij}^\top\Omega_{ij}J_{ij}.
$$

For $m$ independent measurements per edge:

$$
F_m=mF_1.
$$

For a graph with $n$ nodes and $c$ connected components, the expected rank and nullity are:

```math
\mathrm{rank}(F) = 3(n-c)
```

```math
\dim(\ker(F)) = 3c
```

For five poses and two connected components, the expected rank is 9, with nullity 6.

## Experimental Setup

The synthetic graph contains five nodes and six directed edges. Connectivity is defined on the underlying undirected graph.

```mermaid
graph LR
    A((1)) <--> B((2))
    C((3)) --> D((4))
    D <--> E((5))
    E --> C
```

| Parameter | Value |
|---|---|
| Pose space | SE(2) |
| Nodes | 5 |
| Directed edges | 6 |
| Connected components | {1, 2} and {3, 4, 5} |
| Full parameter dimension | 15 |
| Observable dimension | 9 |
| Unobservable dimension | 6 |
| Measurements per edge | 1, 2, 5, 10, 20, 50, 100, 150 |
| Monte Carlo trials per setting and approach | 60 |
| Random seed | 7 |
| Optimisation algorithm | L-BFGS-B |

## Anchored vs. Quotient-Space Analysis

Two different approaches are implemented to investigate estimation uncertainty in the presence of gauge freedom.

### 1. Anchored Approach

The anchored approach removes gauge ambiguity by fixing one pose in each connected component.

In this experiment:

- Poses 1 and 3 are fixed to their ground-truth values.
- Poses 2, 4 and 5 are estimated.
- The optimisation problem has nine free parameters.
- The corresponding information submatrix is extracted from the full information matrix.
- Empirical covariance is compared with the pseudoinverse of the reduced information matrix.

### 2. Quotient-Space Approach

The quotient-space approach explicitly accounts for gauge freedom without fixing reference poses during optimisation.

The procedure consists of:

1. Optimising all five poses simultaneously.
2. Aligning the estimated poses to the ground truth using one right gauge transformation per connected component.
3. Computing the estimation errors in the Lie algebra.
4. Identifying the observable eigenspace of the full information matrix.
5. Projecting the empirical covariance and the information-based CRB onto the nine-dimensional observable subspace.

The full information-based bound is computed using the Moore–Penrose pseudoinverse:

```math
\mathrm{CRB}_m = (mF_1)^\dagger
```

Let $U$ denote the matrix whose columns span the observable eigenspace. The projected covariance and CRB are:

```math
C_{\mathrm{obs}} = U^\top C U
```

```math
\mathrm{CRB}_{\mathrm{obs}} = U^\top \mathrm{CRB}_m U
```

```math
\mathrm{CRB}_{\mathrm{obs}} = U^\top \mathrm{CRB}_m U
```

### Comparison

| Anchored Approach | Quotient-Space Approach |
|---|---|
| Fixed reference poses | No fixed reference poses during optimisation |
| 9 optimisation parameters | 15 optimisation parameters |
| Gauge freedom removed through constraints | Gauge freedom handled through alignment and projection |
| Reduced information matrix | Full singular information matrix |
| Covariance in free-node coordinates | Covariance in the observable subspace |

Ground-truth anchoring and alignment are used for controlled simulation and evaluation, not as a claim that absolute reference frames can be recovered from relative observations alone.

## Monte Carlo Simulation

Monte Carlo simulations are performed to investigate how estimation uncertainty changes as the number of independent measurements increases.

For each value of $m$:

1. Generate independent noisy relative measurements.
2. Estimate the camera poses.
3. Compute estimation errors.
4. Estimate the empirical covariance matrix.
5. Compute the corresponding information-based Cramér–Rao bound.
6. Compare the empirical covariance and the theoretical reference bound.

The empirical covariance is calculated as:

$$
\widehat C_m =
\frac{1}{N-1}
\sum_{k=1}^{N}
(e_k-\bar e)(e_k-\bar e)^\top.
$$

The experiment examines the symmetrised covariance difference:

$$
D_m =
\operatorname{Sym}
\left(
\widehat C_m-\operatorname{CRB}_m
\right).
$$

Two main diagnostics are considered:

- Eigenvalues of the covariance difference.
- Frobenius norm of the covariance difference.

The Frobenius norm is defined as:

$$
\|D_m\|_F =
\sqrt{\sum_{i,j}|(D_m)_{ij}|^2}.
$$

## Numerical Results

### Fisher Information Matrix

The experiment confirms the expected singularity of the information matrix.

| Property | Result |
|---|---:|
| Matrix dimension | 15 x 15 |
| Expected rank | 9 |
| Observed rank | 9 |
| Expected zero eigenvalues | 6 |
| Observed zero eigenvalues | 6 |
| Smallest positive eigenvalue | 96.949 |
| Largest eigenvalue | 4420.366 |

The six numerically zero eigenvalues are consistent with the two independent gauge freedoms associated with the disconnected components.

### Empirical Covariance and CRB

Selected covariance trace results from the numerical experiment:

| Measurements per edge | Anchored empirical | Anchored CRB | Quotient empirical | Quotient CRB |
|---:|---:|---:|---:|---:|
| 1 | 2.987e-2 | 3.845e-2 | 8.396e-3 | 1.993e-2 |
| 10 | 3.217e-3 | 3.845e-3 | 8.262e-4 | 1.993e-3 |
| 50 | 5.748e-4 | 7.689e-4 | 1.727e-4 | 3.987e-4 |
| 150 | 1.785e-4 | 2.563e-4 | 5.409e-5 | 1.329e-4 |

All 60 Monte Carlo trials succeeded for each reported measurement setting and estimation approach.

Both empirical covariance traces and information-based bounds decrease as the number of measurements increases.

### Interpretation and Limitations

The information matrix is constructed through a local, noise-free linearisation.

Empirical covariance traces are below the corresponding reference bounds in the reported run, and the difference matrices have negative eigenvalues.

These findings do not establish classical CRB inequality satisfaction or asymptotic efficiency. A decreasing absolute covariance difference alone is insufficient to demonstrate relative convergence.

Finite Monte Carlo sample size, estimator bias, coordinate conventions and the local information approximation should be investigated further.

## Visualisations

Running the script generates several diagnostic plots:

- Ground-truth camera poses.
- Injected measurement noise.
- Estimated poses using anchored MLE.
- Objective function values across optimisation evaluations.
- Relative estimation error norms.
- Rotational and translational error components.
- Fisher information matrix heatmap.
- Fisher information matrix eigenvalue spectrum.
- Anchored covariance difference eigenvalues.
- Quotient-space covariance difference eigenvalues.
- Frobenius norm of the covariance difference for both approaches.

These visualisations provide insight into the geometric and statistical properties of the estimation problem.

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Linear algebra and numerical computations |
| SciPy | Nonlinear optimisation and matrix exponential |
| Matplotlib | Scientific visualisation |
| LaTeX | Mathematical notation and documentation |

## Getting Started

### Requirements

- Python 3
- NumPy
- SciPy
- Matplotlib

### Installation

Install the required Python libraries:

```bash
pip install numpy scipy matplotlib
```

Alternatively, if a `requirements.txt` file is provided:

```bash
pip install -r requirements.txt
```

### Execution

Save the Python source as `pose_graph_se2.py` and run the experiment from the repository root:

```bash
python pose_graph_se2.py
```

The script generates synthetic measurements internally. No external dataset is required.

Numerical results are printed to the terminal, while diagnostic figures are displayed interactively.

Depending on the Matplotlib backend, individual plot windows may need to be closed before execution continues.

The complete Monte Carlo experiment can be computationally expensive.

## Configuration

The following parameters can be modified at the beginning of the Python script:

```python
RNG_SEED = 7

M_DEMO = 1

M_VALUES = [1, 2, 5, 10, 20, 50, 100, 150]

N_MC = 60

PRINT_PREC = 6

ZERO_EIG_TOL = 1e-9
```

| Parameter | Description |
|---|---|
| `RNG_SEED` | Random seed for reproducibility |
| `M_DEMO` | Number of measurements per edge in the demonstration |
| `M_VALUES` | Measurement counts used in Monte Carlo simulations |
| `N_MC` | Number of Monte Carlo trials per setting |
| `PRINT_PREC` | Numerical output precision |
| `ZERO_EIG_TOL` | Tolerance for identifying zero eigenvalues |

For a quick exploratory run, reduce the number of measurement settings and Monte Carlo trials. The covariance calculation requires at least ten successful trials per setting.

## Applications

The mathematical methods explored in this project are relevant to several research and engineering fields:

- Computer Vision
- Camera Network Localisation
- Robotics
- Simultaneous Localisation and Mapping (SLAM)
- Sensor Fusion
- Statistical Estimation
- Geometric Optimisation
- Uncertainty Quantification
- Information Geometry

This implementation is a controlled synthetic 2D experiment rather than a complete camera calibration or SLAM system.

## Future Developments

Potential extensions of this project include:

- Extension from SE(2) to SE(3).
- Larger and more complex pose graphs.
- Automatic detection of connected components.
- Analytical Jacobian implementations.
- Sparse matrix representations.
- Alternative noise models.
- Robust estimation in the presence of outliers.
- Parallelisation of Monte Carlo simulations.
- Investigation of relative asymptotic covariance convergence.
- Validation using real-world camera measurements.

## Author

**Michele Bertini**

Master's Degree in Mathematical Engineering  
Specialisation in Statistical Learning  
Politecnico di Milano

### Master's Thesis

*Analytical estimation of the error on the absolute measure of position of a system of cameras*

**Supervisors:**

- Prof. Marco Compagnoni
- Prof. Roberto Notari

## Academic Context

This project was developed as part of my Master's thesis research at Politecnico di Milano, combining differential geometry, probability theory, statistical estimation, numerical optimisation and scientific computing.

The repository is intended to document the numerical methodology and provide a reproducible implementation of the mathematical concepts investigated in the thesis.
