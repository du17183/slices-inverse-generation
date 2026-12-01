"""Ensure each factor can bind independently, and valid EOS bypasses edge reserves."""
from test_common_policy import FACTORS, GRAMMAR, EndpointPolicy, json, ROOT
from common_policy import CommonPolicyPrefix


def test_case(words, horizon, token, expected):
    actual = []
    for arm in FACTORS:
        prefix = CommonPolicyPrefix(GRAMMAR, EndpointPolicy(3), arm, horizon)
        for word in words.split():
            prefix.append(word)
        actual.append(token in prefix.allowed())
    assert actual == expected, (words, token, expected, actual)
    return {"prefix": words, "horizon": horizon, "next_token": token, "allowed": dict(zip(FACTORS, actual))}


tests = [
    test_case("Si 0 0 -oo", 7, "0", [True, True, False, False]),
    test_case("Si Si Si Si Si Si 0 0 -oo 0 0 o-o 0 0 oo-", 18, "0", [True, False, True, False]),
    test_case("Si 0 0 -oo 0 0 o-o 0 0 oo-", 11, "<", [True, True, True, True]),
]
with (ROOT / "results/budget_factors.json").open("x") as f:
    json.dump(tests, f, indent=2)
print("Three non-vacuity cases passed.")
