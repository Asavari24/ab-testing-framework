"""Ship / no-ship decision rule combining SRM, the primary metric, and guardrails."""


def decide(primary, guardrails, srm, require_positive=True):
    """Return a ship decision with human-readable reasons.

    primary: dict from welch_ttest for the primary metric.
    guardrails: list of dicts from check_guardrail.
    srm: dict from srm_check.
    """
    reasons = []
    ship = True

    if srm.get("srm_detected"):
        ship = False
        reasons.append("SRM detected: allocation does not match the intended split; "
                       "results are not trustworthy.")

    if not primary["significant"]:
        ship = False
        reasons.append("Primary metric is not statistically significant.")
    elif require_positive and primary["abs_diff"] <= 0:
        ship = False
        reasons.append("Primary metric moved in the wrong direction.")

    breached = [g for g in guardrails if g.get("breached")]
    if breached:
        ship = False
        reasons.append(f"{len(breached)} guardrail metric(s) breached.")

    if ship:
        reasons.append("Primary metric significant and positive, no SRM, no guardrail breach.")

    return {"ship": bool(ship), "reasons": reasons}
