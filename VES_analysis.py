"""
SCHLUMBERGER VES ANALYSIS
========================

1-D electrical resistivity sounding analysis.

Input Excel workbook:
    A = AB/2 (m)
    B = MN/2 (m)
    C = Geometric factor K (m)
    D = Resistance (ohm)
    E = Apparent resistivity (ohm m)

Each worksheet represents one sounding.
The first row contains column headers.

Requirements:
    numpy
    scipy
    openpyxl
    matplotlib

Run:
    python ves_analysis.py "VES data all.xlsx" "VES_results"

Options:
    python ves_analysis.py "VES data all.xlsx" "VES_results_2" --starts 12

Validation:
    python ves_analysis.py --validate

Assumptions:
    Symmetric, collinear Schlumberger electrodes.
    Horizontal, isotropic, homogeneous layers.
    Bottom layer is an infinite half-space.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import least_squares
from scipy.special import j0
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


# ============================================================
# 1. MODEL SETTINGS
# ============================================================

RHO_MIN = 0.5
RHO_MAX = 20000.0

H_MIN = 0.3
H_MAX = 300.0

DEFAULT_STARTS = 6
DEFAULT_SEED = 43871

K_TOLERANCE = 0.01
RHO_TOLERANCE = 0.01

MAX_FUNCTION_EVALUATIONS = 250


# ============================================================
# 2. SCHLUMBERGER FORWARD MODEL
# ============================================================

class Schlumberger:

    """
    Finite-MN Schlumberger response.

    Uses:
        Pekeris resistivity transform
        Bessel J0 integral
        Numerical Gauss quadrature

    Input:
        s = AB/2
        b = MN/2

    Output:
        Apparent resistivity in ohm metres
    """

    def __init__(self, s, b, grid_size=850):

        self.s = np.asarray(s, dtype=float)
        self.b = np.asarray(b, dtype=float)

        if np.any(self.b <= 0):
            raise ValueError("MN/2 must be positive.")

        if np.any(self.s <= self.b):
            raise ValueError("AB/2 must exceed MN/2.")

        self.lam = np.geomspace(
            1e-6,
            60.0,
            grid_size + 1
        )

        nodes, weights = np.polynomial.legendre.leggauss(4)

        left = self.lam[:-1]
        right = self.lam[1:]

        W = []

        for a, bb in zip(self.s, self.b):

            count = np.maximum(
                1,
                np.ceil(
                    (right - left) * (a + bb) / 1.5
                ).astype(int)
            )

            idx = np.repeat(
                np.arange(grid_size),
                count
            )

            offset = (
                np.arange(len(idx))
                - np.repeat(
                    np.cumsum(count) - count,
                    count
                )
            )

            width = (
                right[idx] - left[idx]
            ) / count[idx]

            x = (
                left[idx, None]
                + width[:, None]
                * (
                    offset[:, None]
                    + (nodes + 1) / 2
                )
            )

            v = (
                (a*a - bb*bb) / (2*bb)
                * (
                    j0(x * (a-bb))
                    - j0(x * (a+bb))
                )
                * width[:, None]
                * weights / 2
            )

            x = x.ravel()
            v = v.ravel()

            i = np.repeat(idx, 4)

            out = np.zeros(grid_size + 1)

            interior = (
                (i > 0)
                & (i < grid_size - 1)
            )

            ii = i[interior]
            xx = x[interior]
            vv = v[interior]

            ids = np.stack([
                ii-1,
                ii,
                ii+1,
                ii+2
            ])

            # Cubic interpolation of the transform.

            for k in range(4):

                u = np.ones(len(ii))

                for j in range(4):

                    if j != k:

                        u *= (
                            (xx-self.lam[ids[j]])
                            /
                            (
                                self.lam[ids[k]]
                                - self.lam[ids[j]]
                            )
                        )

                out += np.bincount(
                    ids[k],
                    weights=vv*u,
                    minlength=grid_size+1
                )

            # Linear interpolation at grid boundaries.

            ii = i[~interior]
            xx = x[~interior]
            vv = v[~interior]

            f = (
                (xx-self.lam[ii])
                /
                (
                    self.lam[ii+1]
                    - self.lam[ii]
                )
            )

            out += np.bincount(
                ii,
                weights=vv*(1-f),
                minlength=grid_size+1
            )

            out += np.bincount(
                ii+1,
                weights=vv*f,
                minlength=grid_size+1
            )

            W.append(out)

        self.W = np.array(W)

    def __call__(self, rho, h):

        rho = np.asarray(rho, dtype=float)
        h = np.asarray(h, dtype=float)

        if len(h) != len(rho)-1:
            raise ValueError(
                "Number of thicknesses must equal layers minus one."
            )

        T = np.full_like(
            self.lam,
            rho[-1]
        )

        # Bottom-up Pekeris recursion.

        for j in range(
            len(h)-1,
            -1,
            -1
        ):

            u = np.tanh(
                self.lam * h[j]
            )

            T = (
                rho[j]
                * (T + rho[j]*u)
                /
                (rho[j] + T*u)
            )

        return (
            rho[0]
            + np.einsum(
                "ij,j->i",
                self.W,
                T-rho[0]
            )
        )


# ============================================================
# 3. ANALYTICAL VALIDATION
# ============================================================

def validate_forward():

    print("\nRunning forward-model validation...\n")

    a = np.array([
        1, 2, 5, 10, 30, 75, 150
    ], dtype=float)

    b = np.array([
        0.5, 0.5, 0.5, 1, 5, 10, 25
    ], dtype=float)

    f = Schlumberger(a, b)

    # Test 1: homogeneous earth.

    result = f(
        np.array([100.0, 100.0]),
        np.array([5.0])
    )

    np.testing.assert_allclose(
        result,
        100.0,
        rtol=1e-8
    )

    print("PASS: Homogeneous earth")

    # Test 2: independent two-layer image series.

    cases = [
        (100.0, 20.0, 5.0),
        (20.0, 200.0, 1.0),
        (300.0, 10.0, 20.0)
    ]

    for r1, r2, h in cases:

        k = (r2-r1)/(r2+r1)

        exact = np.full_like(a, r1)

        for n in range(1, 1500):

            exact += (
                (a*a-b*b)/(2*b)
                * 2*r1*k**n
                * (
                    1/np.sqrt(
                        (a-b)**2 + (2*n*h)**2
                    )
                    -
                    1/np.sqrt(
                        (a+b)**2 + (2*n*h)**2
                    )
                )
            )

        numerical = f(
            np.array([r1, r2]),
            np.array([h])
        )

        np.testing.assert_allclose(
            numerical,
            exact,
            rtol=1e-5
        )

        error = np.max(
            np.abs(numerical/exact-1)
        )

        print(
            f"PASS: {r1}/{r2} ohm m, "
            f"h={h} m, "
            f"max relative error={error:.3e}"
        )

    print("\nAll validation tests passed.\n")


# ============================================================
# 4. READ EXCEL DATA
# ============================================================

def load_data(path):

    wb = load_workbook(
        path,
        read_only=True,
        data_only=True
    )

    stations = {}

    for ws in wb:

        rows = []

        for row_number, row in enumerate(
            ws.iter_rows(values_only=True),
            start=1
        ):

            if row_number == 1:
                continue

            values = (
                list(row[:5])
                + [None]*5
            )[:5]

            if all(
                v is None
                for v in values
            ):
                continue

            try:

                a, b, k, resistance, rho = map(
                    float,
                    values
                )

                if not np.all(
                    np.isfinite([
                        a,
                        b,
                        k,
                        resistance,
                        rho
                    ])
                ):
                    raise ValueError()

                if not (
                    0 < b < a
                    and k > 0
                    and resistance > 0
                    and rho > 0
                ):
                    raise ValueError()

            except (ValueError, TypeError):

                raise ValueError(
                    f"Invalid data: sheet '{ws.title}', "
                    f"row {row_number}. "
                    "Columns A:E must contain positive numbers."
                )

            flags = []

            # Theoretical Schlumberger geometric factor.

            k_theory = (
                np.pi
                * (a*a-b*b)
                / (2*b)
            )

            if abs(
                k/k_theory-1
            ) > K_TOLERANCE:

                flags.append(
                    "Check geometric factor"
                )

            # Check apparent resistivity.

            rho_check = k*resistance

            if abs(
                rho/rho_check-1
            ) > RHO_TOLERANCE:

                flags.append(
                    "Check apparent resistivity"
                )

            rows.append({

                "row": row_number,
                "a": a,
                "b": b,
                "k": k,
                "R": resistance,
                "rho": rho,
                "flag": "; ".join(flags)

            })

        if rows:

            stations[ws.title] = rows

    wb.close()

    if not stations:

        raise ValueError(
            "No valid VES soundings found."
        )

    return stations


# ============================================================
# 5. CURVE CLASSIFICATION
# ============================================================

def curve_type(rho):

    rho = np.asarray(
        rho,
        dtype=float
    )

    if len(rho) == 2:

        if rho[1] > rho[0]:
            return "Increasing"

        if rho[1] < rho[0]:
            return "Decreasing"

        return "Equal"

    result = ""

    for a, b, c in zip(
        rho,
        rho[1:],
        rho[2:]
    ):

        if a < b < c:
            result += "A"

        elif a > b > c:
            result += "Q"

        elif b > a and b > c:
            result += "K"

        elif b < a and b < c:
            result += "H"

        else:
            result += "="

    return result


# ============================================================
# 6. ERROR CALCULATIONS
# ============================================================

def relative_rms(observed, predicted):

    observed = np.asarray(observed)
    predicted = np.asarray(predicted)

    return float(

        100 * np.sqrt(

            np.mean(

                (
                    (predicted-observed)
                    / observed
                )**2

            )

        )

    )


def log_rms(observed, predicted):

    return float(

        100 * np.sqrt(

            np.mean(

                np.log(
                    predicted/observed
                )**2

            )

        )

    )


# ============================================================
# 7. PARAMETER BOUNDS
# ============================================================

def parameter_bounds(n):

    lower = np.log(

        [RHO_MIN]*n
        + [H_MIN]*(n-1)

    )

    upper = np.log(

        [RHO_MAX]*n
        + [H_MAX]*(n-1)

    )

    return lower, upper


def split_parameters(p, n):

    rho = np.exp(
        p[:n]
    )

    h = np.exp(
        p[n:]
    )

    return rho, h


# ============================================================
# 8. INVERSION RESIDUALS
# ============================================================

def residuals(p, forward, observed, n):

    rho, h = split_parameters(
        p,
        n
    )

    predicted = forward(
        rho,
        h
    )

    predicted = np.maximum(
        predicted,
        1e-12
    )

    return np.log(

        predicted/observed

    )


# ============================================================
# 9. MULTI-START INVERSION
# ============================================================

def fit_model(
    forward,
    observed,
    n,
    starts=DEFAULT_STARTS,
    seed=DEFAULT_SEED
):

    rng = np.random.default_rng(
        seed
    )

    lower, upper = parameter_bounds(
        n
    )

    best = None

    for attempt in range(starts):

        if attempt == 0:

            log_rho = np.interp(

                np.linspace(
                    0,
                    len(observed)-1,
                    n
                ),

                np.arange(
                    len(observed)
                ),

                np.log(
                    observed
                )

            )

        else:

            log_rho = rng.uniform(

                np.log(
                    observed.min()
                ),

                np.log(
                    observed.max()
                ),

                n

            )

        log_h = np.log(

            1.3 * 3.0**np.arange(
                n-1
            )

        )

        if attempt > 0:

            log_h += rng.uniform(
                -1,
                1,
                n-1
            )

        initial = np.r_[
            log_rho,
            log_h
        ]

        initial = np.clip(

            initial,

            lower+1e-8,

            upper-1e-8

        )

        solution = least_squares(

            residuals,

            initial,

            bounds=(
                lower,
                upper
            ),

            args=(
                forward,
                observed,
                n
            ),

            max_nfev=MAX_FUNCTION_EVALUATIONS,

            ftol=1e-8,

            xtol=1e-8,

            gtol=1e-8

        )

        if (

            best is None

            or solution.cost < best.cost

        ):

            best = solution

    return best


# ============================================================
# 10. MODEL COMPARISON
# ============================================================

def process_station(
    rows,
    max_layers,
    starts,
    seed
):

    rows = sorted(

        rows,

        key=lambda r: r["a"]

    )

    a = np.array([
        r["a"] for r in rows
    ])

    b = np.array([
        r["b"] for r in rows
    ])

    observed = np.array([
        r["rho"] for r in rows
    ])

    if len(observed) < 6:

        raise ValueError(
            "At least six observations are required."
        )

    forward = Schlumberger(
        a,
        b
    )

    candidates = []

    for n in range(

        2,

        max_layers+1

    ):

        parameter_count = 2*n-1

        if parameter_count >= len(observed):

            continue

        solution = fit_model(

            forward,

            observed,

            n,

            starts,

            seed

        )

        rho, h = split_parameters(

            solution.x,

            n

        )

        predicted = forward(

            rho,

            h

        )

        if np.any(predicted <= 0):

            continue

        log_residual = np.log(

            predicted/observed

        )

        sse = float(

            np.sum(

                log_residual**2

            )

        )

        N = len(observed)

        bic = (

            N*np.log(

                max(
                    sse/N,
                    1e-30
                )

            )

            + parameter_count*np.log(N)

        )

        lower, upper = parameter_bounds(
            n
        )

        bound_hit = bool(

            np.any(

                solution.x-lower < 0.01

            )

            or np.any(

                upper-solution.x < 0.01

            )

        )

        candidates.append({

            "n": n,

            "rho": rho,

            "h": h,

            "predicted": predicted,

            "relative_rms": relative_rms(

                observed,

                predicted

            ),

            "log_rms": log_rms(

                observed,

                predicted

            ),

            "bic": float(bic),

            "bound_hit": bound_hit,

            "converged": bool(

                solution.success

            ),

            "type": curve_type(

                rho

            )

        })

    if not candidates:

        raise RuntimeError(

            "No valid candidate model was obtained."

        )

    # Prefer converged candidates when available.

    converged = [

        m for m in candidates

        if m["converged"]

    ]

    pool = (

        converged

        if converged

        else candidates

    )

    best = min(

        pool,

        key=lambda m: m["bic"]

    )

    return (

        rows,

        observed,

        best,

        candidates

    )


# ============================================================
# 11. QUALITY CONTROL
# ============================================================

def quality_control(
    rows,
    observed,
    predicted
):

    notes = []

    for i, row in enumerate(rows):

        residual_pct = (

            predicted[i]
            / observed[i]

            - 1

        ) * 100

        flags = []

        if row["flag"]:

            flags.append(

                row["flag"]

            )

        if abs(residual_pct) > 20:

            flags.append(

                "Review large residual"

            )

        elif abs(residual_pct) > 15:

            flags.append(

                "Watch residual"

            )

        # Repeated spacings are retained.

        if i > 0:

            if np.isclose(

                row["a"],

                rows[i-1]["a"],

                rtol=1e-8,

                atol=1e-8

            ):

                flags.append(

                    "Repeated AB/2 retained"

                )

        notes.append(

            "; ".join(flags)

            if flags

            else "OK"

        )

    return notes


# ============================================================
# 12. CURVE PLOTS
# ============================================================

def create_figure(
    name,
    rows,
    observed,
    model
):

    a = np.array([

        r["a"] for r in rows

    ])

    fig, axes = plt.subplots(

        1,

        3,

        figsize=(15, 5),

        gridspec_kw={

            "width_ratios": [
                2.1,
                1,
                1.2
            ]

        }

    )

    ax, bx, cx = axes

    # Apparent resistivity curve.

    ax.loglog(

        a,

        observed,

        "o",

        label="Observed"

    )

    ax.loglog(

        a,

        model["predicted"],

        "-",

        label="Predicted"

    )

    ax.set_xlabel(

        "AB/2 (m)"

    )

    ax.set_ylabel(

        "Apparent resistivity (ohm m)"

    )

    ax.set_title(

        f'{name}\n'

        f'Type {model["type"]}, '

        f'{model["n"]} layers\n'

        f'RMS log = {model["log_rms"]:.2f}%'

    )

    ax.grid(

        True,

        which="both",

        alpha=0.3

    )

    ax.legend()

    # Layer model.

    rho = model["rho"]

    h = model["h"]

    depths = np.r_[

        0,

        np.cumsum(h)

    ]

    bottom = max(

        depths[-1]*1.3,

        10

    )

    edges = np.r_[

        depths,

        bottom

    ]

    for i in range(len(rho)):

        bx.plot(

            [

                rho[i],

                rho[i]

            ],

            [

                edges[i],

                edges[i+1]

            ],

            linewidth=2

        )

        if i < len(rho)-1:

            bx.plot(

                [

                    rho[i],

                    rho[i+1]

                ],

                [

                    edges[i+1],

                    edges[i+1]

                ],

                color="black"

            )

    bx.set_xscale(

        "log"

    )

    bx.set_ylim(

        bottom,

        0

    )

    bx.set_xlabel(

        "Resistivity (ohm m)"

    )

    bx.set_ylabel(

        "Depth (m)"

    )

    bx.set_title(

        "Layer model"

    )

    bx.grid(

        True,

        alpha=0.3

    )

    # Residual plot.

    residual_pct = (

        model["predicted"]

        / observed

        - 1

    )*100

    cx.semilogx(

        a,

        residual_pct,

        "o-"

    )

    cx.axhline(

        0,

        color="black",

        linewidth=1

    )

    cx.set_xlabel(

        "AB/2 (m)"

    )

    cx.set_ylabel(

        "Residual (%)"

    )

    cx.set_title(

        "Relative residuals"

    )

    cx.grid(

        True,

        which="both",

        alpha=0.3

    )

    fig.tight_layout()

    return fig


# ============================================================
# 13. EXCEL FORMATTING
# ============================================================

def format_sheet(ws):

    ws.freeze_panes = "B2"

    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:

        cell.font = Font(

            bold=True,

            color="FFFFFF"

        )

        cell.fill = PatternFill(

            "solid",

            fgColor="173B50"

        )

        cell.alignment = Alignment(

            vertical="center",

            wrap_text=True

        )

    ws.row_dimensions[1].height = 30

    for column in ws.columns:

        letter = get_column_letter(

            column[0].column

        )

        width = max(

            len(

                str(

                    cell.value

                    if cell.value is not None

                    else ""

                )

            )

            for cell in column

        )

        ws.column_dimensions[letter].width = min(

            48,

            max(

                14,

                width+2

            )

        )


# ============================================================
# 14. MAIN ANALYSIS
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(

            "Schlumberger VES analysis"

        )

    )

    parser.add_argument(

        "workbook",

        nargs="?"

    )

    parser.add_argument(

        "output",

        nargs="?"

    )

    parser.add_argument(

        "--max-layers",

        type=int,

        choices=[2, 3, 4, 5],

        default=5

    )

    parser.add_argument(

        "--starts",

        type=int,

        default=DEFAULT_STARTS

    )

    parser.add_argument(

        "--seed",

        type=int,

        default=DEFAULT_SEED

    )

    parser.add_argument(

        "--validate",

        action="store_true"

    )

    args = parser.parse_args()

    if args.validate:

        validate_forward()

        return

    if not args.workbook or not args.output:

        parser.error(

            "Provide input workbook and output folder."

        )

    if args.starts < 1:

        parser.error(

            "--starts must be positive."

        )

    input_path = Path(

        args.workbook

    )

    output_path = Path(

        args.output

    )

    if not input_path.is_file():

        parser.error(

            f"Workbook not found: {input_path}"

        )

    if output_path.exists():

        if any(

            output_path.iterdir()

        ):

            parser.error(

                "Output folder is not empty. "
                "Choose a new folder."

            )

    output_path.mkdir(

        parents=True,

        exist_ok=True

    )

    stations = load_data(

        input_path

    )

    print(

        f"\nLoaded {len(stations)} soundings.\n"

    )

    # Create output workbook.

    wb = Workbook()

    summary = wb.active

    summary.title = "Summary"

    summary.append([

        "Station",

        "Observations",

        "Layers",

        "Curve type",

        "RMS relative (%)",

        "RMS log (%)",

        "BIC",

        "Bound hit",

        "Converged"

    ])

    layers = wb.create_sheet(

        "Layer models"

    )

    layers.append([

        "Station",

        "Layer",

        "Resistivity (ohm m)",

        "Thickness (m)",

        "Base depth (m)"

    ])

    measurements = wb.create_sheet(

        "Measurements"

    )

    measurements.append([

        "Station",

        "Source row",

        "AB/2 (m)",

        "MN/2 (m)",

        "K (m)",

        "Resistance (ohm)",

        "Observed (ohm m)",

        "Predicted (ohm m)",

        "Residual (%)",

        "Log residual",

        "QC"

    ])

    comparison = wb.create_sheet(

        "Model comparison"

    )

    comparison.append([

        "Station",

        "Layers",

        "Curve type",

        "RMS relative (%)",

        "RMS log (%)",

        "BIC",

        "Bound hit",

        "Converged"

    ])

    method = wb.create_sheet(

        "Method"

    )

    method.append([

        "Item",

        "Method"

    ])

    method_rows = [

        (

            "Geometry",

            "Symmetric finite-MN Schlumberger"

        ),

        (

            "Forward model",

            "Pekeris recursion and Bessel J0 integration"

        ),

        (

            "Earth model",

            "Horizontal isotropic layers over a half-space"

        ),

        (

            "Inversion",

            "Bounded nonlinear least squares in log parameters"

        ),

        (

            "Selection",

            "Minimum BIC among converged candidates"

        ),

        (

            "Resistivity bounds",

            f"{RHO_MIN} to {RHO_MAX} ohm m"

        ),

        (

            "Thickness bounds",

            f"{H_MIN} to {H_MAX} m"

        ),

        (

            "Starts",

            str(args.starts)

        ),

        (

            "Random seed",

            str(args.seed)

        ),

        (

            "RMS relative",

            "100 sqrt(mean(((pred-obs)/obs)^2))"

        ),

        (

            "RMS log",

            "100 sqrt(mean(ln(pred/obs)^2))"

        ),

        (

            "BIC",

            "N ln(S/N) + (2L-1) ln(N), S=sum(log residual squared)"

        ),

        (

            "QC",

            "All valid readings retained. Flags require review."

        ),

        (

            "Limitations",

            "Nonunique 1-D models. No formal confidence intervals."

        )

    ]

    for row in method_rows:

        method.append(

            row

        )

    pdf_path = (

        output_path

        / "VES_curves.pdf"

    )

    with PdfPages(

        pdf_path

    ) as pdf:

        for number, (

            name,

            raw_rows

        ) in enumerate(

            stations.items(),

            start=1

        ):

            print(

                f"Processing {name}...",

                flush=True

            )

            (

                rows,

                observed,

                best,

                candidates

            ) = process_station(

                raw_rows,

                args.max_layers,

                args.starts,

                args.seed

            )

            predicted = best[

                "predicted"

            ]

            flags = quality_control(

                rows,

                observed,

                predicted

            )

            summary.append([

                name,

                len(rows),

                best["n"],

                best["type"],

                best["relative_rms"],

                best["log_rms"],

                best["bic"],

                best["bound_hit"],

                best["converged"]

            ])

            # Write layer parameters.

            depth = 0.0

            for i, rho in enumerate(

                best["rho"]

            ):

                if i < len(best["h"]):

                    h = float(

                        best["h"][i]

                    )

                    depth += h

                    base_depth = depth

                else:

                    h = None

                    base_depth = None

                layers.append([

                    name,

                    i+1,

                    float(rho),

                    h,

                    base_depth

                ])

            # Write measurements and residuals.

            for i, row in enumerate(rows):

                residual_pct = (

                    predicted[i]

                    / observed[i]

                    - 1

                )*100

                measurements.append([

                    name,

                    row["row"],

                    row["a"],

                    row["b"],

                    row["k"],

                    row["R"],

                    row["rho"],

                    float(predicted[i]),

                    float(residual_pct),

                    float(

                        np.log(

                            predicted[i]

                            / observed[i]

                        )

                    ),

                    flags[i]

                ])

            # Write alternative models.

            for candidate in candidates:

                comparison.append([

                    name,

                    candidate["n"],

                    candidate["type"],

                    candidate["relative_rms"],

                    candidate["log_rms"],

                    candidate["bic"],

                    candidate["bound_hit"],

                    candidate["converged"]

                ])

            # Generate figures.

            fig = create_figure(

                name,

                rows,

                observed,

                best

            )

            fig.savefig(

                output_path

                / f"Station_{number:03d}.png",

                dpi=180

            )

            pdf.savefig(

                fig

            )

            plt.close(

                fig

            )

            print(

                f'{name}: '

                f'{best["type"]}, '

                f'n={best["n"]}, '

                f'RMS relative='

                f'{best["relative_rms"]:.2f}%, '

                f'RMS log='

                f'{best["log_rms"]:.2f}%, '

                f'bound={best["bound_hit"]}'

            )

    # Format Excel sheets.

    for ws in wb:

        format_sheet(

            ws

        )

    # Save workbook.

    wb.save(

        output_path

        / "VES_summary.xlsx"

    )

    # Save run settings.

    settings = {

        "input": str(input_path),

        "max_layers": args.max_layers,

        "starts": args.starts,

        "seed": args.seed,

        "rho_bounds": [

            RHO_MIN,

            RHO_MAX

        ],

        "thickness_bounds": [

            H_MIN,

            H_MAX

        ],

        "selection": "BIC",

        "automatic_splicing": False,

        "automatic_outlier_removal": False

    }

    with open(

        output_path

        / "settings.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            settings,

            f,

            indent=2

        )

    print(

        "\nAnalysis completed."

    )

    print(

        f"Results saved in: {output_path.resolve()}"

    )


# ============================================================
# 15. PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":

    main()
