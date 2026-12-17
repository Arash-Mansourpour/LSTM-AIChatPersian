from eci_evidence_gate import evaluate
def test_complete_claim_reviewable():
    r=evaluate({"baseline":0.5,"after":0.8,"unseen_test":"holdout-100","independent_judge":"judge-b","reproduction":"pytest -q"})
    assert r["verdict"]=="REVIEWABLE" and abs(r["delta"]-0.3)<1e-9
def test_missing_evidence_blocks():
    assert evaluate({"baseline":0.5,"after":0.9})["verdict"]=="BLOCK"
def test_no_improvement_blocks():
    r=evaluate({"baseline":0.9,"after":0.9,"unseen_test":"h","independent_judge":"j","reproduction":"r"})
    assert r["verdict"]=="BLOCK"
def test_self_judging_blocks():
    r=evaluate({"baseline":0.1,"after":0.9,"unseen_test":"h","independent_judge":"me","reproduction":"r","judge_is_producer":True})
    assert r["verdict"]=="BLOCK"
