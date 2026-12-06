"""Position sizing and exposure caps.

Size: fixed risk per trade — a 2.5-sigma adverse move over the holding period loses `risk_per_trade`
of equity: weight = risk / (risk_sigmas · σ_daily · √h), capped at max_weight.
Caps (checked in order of EV, best first): max positions, max gross, max |net|, max positions per
correlation cluster per side, no new position correlated > max_pair_corr with one held on the same side.
"""
import numpy as np

def position_weight(sigma_daily, h, cfg):
    t = cfg["trading"]
    w = t["risk_per_trade"] / (t["risk_sigmas"] * np.maximum(sigma_daily, 1e-4) * np.sqrt(h))
    return np.minimum(w, t["max_weight"])

def select(cands, held, cluster, corr, cfg):
    """cands: list of dicts {i, side, ev, w} sorted by EV (best first); held: list of dicts {i, side, w}.
    cluster: (N,) labels; corr: (N × N) matrix or None. Returns the accepted candidates."""
    t = cfg["trading"]
    gross = sum(x["w"] for x in held); net = sum(x["side"] * x["w"] for x in held)
    count = len(held)
    per_cl = {}
    for x in held:
        k = (cluster[x["i"]], x["side"]); per_cl[k] = per_cl.get(k, 0) + 1
    held_idx = {x["i"] for x in held}
    same = {+1: [x["i"] for x in held if x["side"] > 0], -1: [x["i"] for x in held if x["side"] < 0]}
    out = []
    for c in cands:
        i, s, w = c["i"], c["side"], c["w"]
        if count >= t["max_positions"]:
            break
        if i in held_idx or gross + w > t["max_gross"] + 1e-12 or abs(net + s * w) > t["max_net"] + 1e-12:
            continue
        cl = cluster[i]
        if cl >= 0 and per_cl.get((cl, s), 0) >= t["max_per_cluster_side"]:
            continue
        if corr is not None and same[s]:
            cc = corr[i, same[s]]
            if np.any(np.nan_to_num(cc, nan=0.0) > t["max_pair_corr"]):
                continue
        out.append(c); held_idx.add(i); same[s].append(i)
        gross += w; net += s * w; count += 1
        if cl >= 0:
            per_cl[(cl, s)] = per_cl.get((cl, s), 0) + 1
    return out
