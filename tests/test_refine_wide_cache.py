from infra.refine.wide_cache import prefix


def test_compare_identity_separately_from_scores_and_order():
    old = [["one", 12], ["two", 11]]
    assert prefix(old, [["one", 11.99], ["two", 10.9], ["three", 7]]) == "identical"
    assert prefix(old, old[::-1]) == "reordered"
    assert prefix(old, [["one", 12], ["three", 10.9], ["two", 10.9]]) == "different_set"
