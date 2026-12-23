from typing import Type
from bare_shift import (
    BareShiftBoundaryEstimator,
    ConfigBareShiftBoundaryEstimator,
    HighFrequencyStrengthBareShiftBoundaryEstimator,
)
from bare_shift_elbow import ElbowHighFrequencyStrengthBareShiftBoundaryEstimator


estimators: dict[str, Type[BareShiftBoundaryEstimator]] = {
    'config': ConfigBareShiftBoundaryEstimator,
    'high_frequency_strength': HighFrequencyStrengthBareShiftBoundaryEstimator,
    'high_frequency_strength_elbow': ElbowHighFrequencyStrengthBareShiftBoundaryEstimator,
}


def create_bare_shift_boundary_estimator(conf) -> BareShiftBoundaryEstimator:
    cls = estimators[conf['bare_shift_boundary_estimator']['type']]
    args = conf['bare_shift_boundary_estimator']['args']
    return cls(**args)
