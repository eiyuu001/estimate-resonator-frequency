"""Select a bare-shift boundary at the first local minimum at/after an elbow.

The elbow is the largest lower gap from the chord joining the first sample
to the first global minimum. This is a geometric heuristic, not Kneedle.
No measurement tolerance, smoothing width, or elbow sensitivity is added.
The existing optional strength_limit remains a separate candidate filter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import numpy.typing as npt
from scipy.signal import find_peaks

from bare_shift import (
    BareShiftBoundary,
    BareShiftDebugOptions,
    HighFrequencyStrengthBareShiftBoundaryEstimator,
)

__all__ = [
    'NoBareShiftBoundaryError',
    'BareShiftElbowSelection',
    'analyze_bare_shift_elbow',
    'plot_bare_shift_elbow',
    'ElbowHighFrequencyStrengthBareShiftBoundaryEstimator',
]


class NoBareShiftBoundaryError(ValueError):
    """No internal local minimum satisfies the boundary-selection rule."""


@dataclass(frozen=True)
class BareShiftElbowSelection:
    elbow_index: int | None
    boundary_index: int
    global_minimum_index: int
    search_start_index: int
    reason: str
    max_chord_gap: float
    normalized_max_chord_gap: float
    local_minimum_indices: tuple[int, ...]
    eligible_minimum_indices: tuple[int, ...]


def analyze_bare_shift_elbow(
    powers: npt.ArrayLike,
    high_frequency_strength: npt.ArrayLike,
    *,
    strength_limit: float | None = None,
) -> BareShiftElbowSelection:
    """Return elbow and boundary indices in the ORIGINAL input arrays.

    Powers may be negative and must be finite and strictly increasing.
    Strength must be finite and nonnegative; it need not be bounded by one.

    A flat internal valley uses SciPy's middle sample (rounded toward the
    lower-power sample for even-length plateaus). Endpoints are not minima.
    Search includes the elbow itself. If there is no lower elbow, search all
    internal minima and record elbow_index=None. If none is eligible, raise
    NoBareShiftBoundaryError rather than silently returning the final row.
    strength_limit is strict (<), matching the existing estimator.

    max_chord_gap is a geometric distance, not statistical confidence.
    """
    power = np.asarray(powers, dtype=np.float64)
    strength = np.asarray(high_frequency_strength, dtype=np.float64)
    if power.ndim != 1 or strength.shape != power.shape or power.size == 0:
        raise ValueError('powers and strength must be matching nonempty 1D arrays')
    if not np.all(np.isfinite(power)) or np.any(np.diff(power) <= 0):
        raise ValueError('powers must be finite and strictly increasing')
    if not np.all(np.isfinite(strength)) or np.any(strength < 0):
        raise ValueError('high_frequency_strength must be finite and nonnegative')
    if strength_limit is not None:
        if not np.isfinite(strength_limit) or strength_limit <= 0:
            raise ValueError('strength_limit must be finite and positive, or None')
    if power.size < 3:
        raise NoBareShiftBoundaryError('At least three power rows are needed for an internal minimum')

    minimum = int(np.argmin(strength))
    elbow: int | None = None
    normalized_gap = 0.0
    scale = float(np.max(strength))
    reason = 'no_interior_elbow_candidate'
    if minimum >= 2:
        # Divide by scale rather than the tiny observed range of a nearly-flat
        # curve. This avoids magnifying roundoff into a spurious clear elbow.
        scaled = strength / scale if scale > 0 else np.zeros_like(strength)
        fraction = (power[:minimum + 1] - power[0]) / (power[minimum] - power[0])
        chord = (1 - fraction) * scaled[0] + fraction * scaled[minimum]
        gap = chord - scaled[:minimum + 1]
        gap[0] = gap[-1] = 0.0
        proposed = int(np.argmax(gap))
        normalized_gap = float(gap[proposed])
        if normalized_gap > np.finfo(np.float64).eps:
            elbow = proposed
            reason = 'elbow_then_first_local_minimum'
        else:
            reason = 'no_lower_elbow'

    start = elbow if elbow is not None else 0
    local_minima = find_peaks(-strength)[0]
    eligible = local_minima[local_minima >= start]
    if strength_limit is not None:
        eligible = eligible[strength[eligible] < strength_limit]
    if eligible.size == 0:
        raise NoBareShiftBoundaryError(
            'No internal local minimum at/after the search start satisfies '
            f'strength_limit; search_start_power={power[start]:g}, '
            f'elbow_found={elbow is not None}, strength_limit={strength_limit}'
        )
    return BareShiftElbowSelection(
        elbow_index=elbow,
        boundary_index=int(eligible[0]),
        global_minimum_index=minimum,
        search_start_index=start,
        reason=reason,
        max_chord_gap=normalized_gap * scale,
        normalized_max_chord_gap=normalized_gap,
        local_minimum_indices=tuple(map(int, local_minima)),
        eligible_minimum_indices=tuple(map(int, eligible)),
    )


def _draw_selection(
    ax: Axes,
    power: np.ndarray,
    strength: np.ndarray,
    selection: BareShiftElbowSelection,
    strength_limit: float | None,
    title: str,
) -> None:
    ax.plot(power, strength, 'o-', color='#315f99', ms=4, lw=1.6, label='FFT high-frequency strength')
    k = selection.global_minimum_index
    if k > 0:
        ax.plot([power[0], power[k]], [strength[0], strength[k]], '--',
                color='#d28630', lw=1.6, label='Chord to first global minimum')
    ax.scatter(power[k], strength[k], s=100, marker='s', facecolors='none',
               edgecolors='#b54c49', lw=1.6, zorder=5, label='First global minimum')
    if selection.local_minimum_indices:
        indices = np.asarray(selection.local_minimum_indices)
        ax.scatter(power[indices], strength[indices], marker='v', s=95,
                   facecolors='none', edgecolors='#777777', zorder=4,
                   label='Internal local minima')
    if selection.elbow_index is not None:
        j = selection.elbow_index
        ax.scatter(power[j], strength[j], s=72, color='#8257a1', zorder=6,
                   label=f'Elbow: {power[j]:g} dB')
        ax.axvline(power[j], color='#8257a1', ls=':', lw=1.3)
        ax.axvspan(power[j], power[-1], color='#16855b', alpha=0.055,
                   label='Search at / after elbow')
        fraction = (power[j] - power[0]) / (power[k] - power[0])
        chord_value = (1 - fraction) * strength[0] + fraction * strength[k]
        ax.annotate('', xy=(power[j], strength[j]), xytext=(power[j], chord_value),
                    arrowprops={'arrowstyle': '<->', 'color': '#8257a1', 'lw': 1.6})
    else:
        ax.text(0.02, 0.96, 'No lower elbow: search all internal minima',
                va='top', transform=ax.transAxes, fontsize=9,
                bbox={'facecolor': 'white', 'alpha': 0.9, 'edgecolor': '#dddddd'})
    b = selection.boundary_index
    ax.scatter(power[b], strength[b], s=85, marker='D', color='#16855b',
               zorder=7, label=f'Boundary: {power[b]:g} dB')
    ax.axvline(power[b], color='#16855b', ls='--', lw=1.3)
    if strength_limit is not None:
        ax.axhline(strength_limit, color='#999999', ls=':', lw=1,
                   label=f'Existing strength limit: {strength_limit:g}')
    ax.set(xlabel='Power (dB)', ylabel='FFT high-frequency strength', title=title)
    ax.grid(alpha=0.18)
    ax.margins(x=0.04, y=0.13)
    ax.legend(loc='best', fontsize=8.5)


def plot_bare_shift_elbow(
    powers: npt.ArrayLike,
    high_frequency_strength: npt.ArrayLike,
    *,
    strength_limit: float | None = None,
    title: str = 'Bare-shift boundary: elbow then first local minimum',
    save_path: str | Path | None = None,
    show: bool = False,
) -> tuple[Figure, Axes, BareShiftElbowSelection]:
    """Analyze and plot exactly the same selection; caller owns the Figure."""
    power = np.asarray(powers, dtype=float)
    strength = np.asarray(high_frequency_strength, dtype=float)
    selection = analyze_bare_shift_elbow(power, strength, strength_limit=strength_limit)
    fig, ax = plt.subplots(figsize=(9.5, 5.7), layout='constrained')
    try:
        _draw_selection(ax, power, strength, selection, strength_limit, title)
        if save_path is not None:
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
        if show:
            plt.show()
    except Exception:
        plt.close(fig)
        raise
    return fig, ax, selection


@dataclass(frozen=True)
class ElbowHighFrequencyStrengthBareShiftBoundaryEstimator(
    HighFrequencyStrengthBareShiftBoundaryEstimator
):
    """Drop-in estimator; inherits the existing strength_limit setting."""

    def estimate_bare_shift_boundary(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        zs: Sequence[Sequence[float]],
        *,
        debug: BareShiftDebugOptions | None = None,
    ) -> BareShiftBoundary:
        x = np.asarray(xs, dtype=float)
        power = np.asarray(ys, dtype=float)
        z = np.asarray(zs, dtype=float)
        if x.ndim != 1 or power.ndim != 1 or z.shape != (power.size, x.size):
            raise ValueError('zs must have shape (len(ys), len(xs))')
        if x.size < 20:
            raise ValueError('At least 20 frequency samples are needed for the existing FFT statistic')
        if not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0) or not np.all(np.isfinite(z)):
            raise ValueError('xs must be finite and increasing; zs must be finite')
        strength = np.asarray([self.compute_high_frequency_strength(row) for row in z])
        selection = analyze_bare_shift_elbow(power, strength, strength_limit=self.strength_limit)
        index = selection.boundary_index
        boundary = BareShiftBoundary(
            low_power=float(power[index]),
            high_power_min=float(power[index + 1]),
            high_power_max=float(power[-1]),
        )
        if debug and debug.artifact_prefix:
            prefix = Path(debug.artifact_prefix)
            prefix.parent.mkdir(parents=True, exist_ok=True)
            figure_path = str(prefix) + '1_high_frequency_strength_elbow.png'
            fig, ax = plt.subplots(figsize=(9.5, 5.7), layout='constrained')
            try:
                _draw_selection(ax, power, strength, selection, self.strength_limit,
                                'Bare-shift boundary: elbow then first local minimum')
                fig.savefig(figure_path, dpi=180, bbox_inches='tight', facecolor='white')
            finally:
                plt.close(fig)
            payload = {
                'powers_db': power.tolist(),
                'high_frequency_strength': strength.tolist(),
                'strength_limit': self.strength_limit,
                'selection': asdict(selection),
                'elbow_power_db': None if selection.elbow_index is None else float(power[selection.elbow_index]),
                'boundary': asdict(boundary),
            }
            Path(str(prefix) + '1_high_frequency_strength_elbow.json').write_text(
                json.dumps(payload, indent=2), encoding='utf-8'
            )
        return boundary
