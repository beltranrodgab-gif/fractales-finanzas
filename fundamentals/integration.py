"""Risk Integration Layer: turns the fundamental view into a CONTROLLED change of an existing position size.

The quantitative engine stays the source of every trade and of its probability. This layer:
  * never creates a trade and never raises a size unless positive adjustments are switched on (they are OFF:
    no test has shown they help — TRIALS rows 87–89);
  * never changes the engine's probability (probability adjustments only after a validated calibration test);
  * with no fundamental record (provider down, company not mapped, stale data) returns the size unchanged:
    unknown is treated as neutral, never as good;
  * caps the size at EXCEPTIONAL_CAP (0 = no new entry, i.e. "manual review before trading") when an exceptional
    filing event is active (bankruptcy, non-reliance/restatement, delisting notice, late filing).
Default: ENABLED = False → identity, so the frozen system is unchanged until a test passes and the user approves.
"""
from dataclasses import dataclass, field
import numpy as np

ENABLED = False
ADJ = {"very low": 0.0, "low": 0.0, "moderate": -0.035, "high": -0.10, "critical": -0.225}   # midpoints of the brief's
POSITIVE = {"very low": 0.03, "low": 0.02}       # ranges; positives exist only to be tested, never on by default
EXCEPTIONAL_CAP = 0.0                            # fraction of the proposed size allowed while an exceptional flag is on
MIN_CONFIDENCE = 0.3                             # below this the score is not trusted → neutral


@dataclass
class Decision:
    size: float
    multiplier: float
    reason: str
    band: str = "unknown"
    details: dict = field(default_factory=dict)


def adjust(proposed_size, p_model=None, risk_score=None, fundamental=None, enabled=None, allow_positive=False,
           use_bands=True, use_exceptional=True):
    """proposed_size: the engine's size (fraction of equity). p_model / risk_score: the engine's own estimates,
    passed through untouched (recorded for the log). fundamental: dict from scoring.snapshot_scores or None."""
    on = ENABLED if enabled is None else enabled
    if not on:
        return Decision(proposed_size, 1.0, "layer disabled")
    if fundamental is None:
        return Decision(proposed_size, 1.0, "no fundamental record (neutral)")
    det = dict(p_model=p_model, risk_score=risk_score, frs=fundamental.get("frs"), confidence=fundamental.get("confidence"))
    if use_exceptional and fundamental.get("exceptional"):
        m = EXCEPTIONAL_CAP
        return Decision(proposed_size * m, m, "exceptional: " + fundamental.get("exceptional_reasons", ""), fundamental.get("band", "unknown"), det)
    frs, conf, b = fundamental.get("frs"), fundamental.get("confidence", 0.0), fundamental.get("band", "unknown")
    if not use_bands or frs is None or not np.isfinite(frs) or conf < MIN_CONFIDENCE:
        return Decision(proposed_size, 1.0, "score unavailable or low confidence (neutral)", b, det)
    a = ADJ.get(b, 0.0)
    if allow_positive and b in POSITIVE:
        a = POSITIVE[b]
    m = 1.0 + a
    return Decision(proposed_size * m, m, f"{b} fundamental risk ({frs:.0f}/100): {a:+.1%}", b, det)
