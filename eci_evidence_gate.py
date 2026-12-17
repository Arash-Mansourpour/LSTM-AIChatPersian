"""ECI federation evidence gate: a claim is reviewable only with baseline,
after, delta, unseen test and independent judge. PASS is never a licence."""
REQUIRED=("baseline","after","unseen_test","independent_judge","reproduction")
def evaluate(claim):
    if not isinstance(claim,dict): return {"verdict":"BLOCK","reasons":["not_a_dict"]}
    reasons=[f"missing:{k}" for k in REQUIRED if not claim.get(k)]
    b,a=claim.get("baseline"),claim.get("after")
    if isinstance(b,(int,float)) and isinstance(a,(int,float)):
        if a<=b: reasons.append("no_measured_improvement")
    elif "baseline" in claim or "after" in claim:
        reasons.append("non_numeric_baseline_after")
    if claim.get("judge_is_producer"): reasons.append("judge_is_producer")
    return {"verdict":"BLOCK" if reasons else "REVIEWABLE","reasons":reasons,
            "delta":(a-b) if isinstance(b,(int,float)) and isinstance(a,(int,float)) else None}
