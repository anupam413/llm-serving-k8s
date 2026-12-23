from __future__ import annotations

import json
import re

import httpx

from servebench.config import Endpoint
from servebench.quality import evaluate, extract_number, make_questions


def test_questions_are_deterministic_and_correct():
    qs = make_questions(10, seed=3)
    assert qs == make_questions(10, seed=3)
    for q in qs:
        nums = [int(x) for x in re.findall(r"\d+", q["prompt"])]
        if q["kind"] == "add":
            assert q["answer"] == nums[0] + nums[1]
        elif q["kind"] == "mul":
            assert q["answer"] == nums[0] * nums[1]
        elif q["kind"] == "compare":
            assert q["answer"] == max(nums)
        elif q["kind"] == "units":
            assert q["answer"] == nums[0] * 60


def test_extract_number():
    assert extract_number("The answer is 1,234.") == 1234
    assert extract_number("-7") == -7
    assert extract_number("no idea") is None


def test_evaluate_accuracy_and_agreement():
    answers = {q["prompt"]: q["answer"] for q in make_questions(20)}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = body["messages"][0]["content"]
        right = answers[prompt]
        # the "int4" model gets every add question wrong by one
        value = right + 1 if body["model"] == "int4" and "+" in prompt else right
        return httpx.Response(200, json={"choices": [{"message": {"content": str(value)}}]})

    eps = [Endpoint(name="fp16", model="fp16", quant="fp16", base_url="http://x/v1"),
           Endpoint(name="int4", model="int4", quant="q4", base_url="http://x/v1")]
    res = evaluate(eps, n=20, transport=httpx.MockTransport(handler))
    assert res["endpoints"]["fp16"]["accuracy"] == 1.0
    assert res["endpoints"]["int4"]["accuracy"] == 0.8  # 4 of 20 questions are additions
    assert res["endpoints"]["int4"]["by_kind"]["add"] == 0.0
    assert res["agreement"]["fp16 vs int4"] == 0.8


def test_merging_checks_recomputes_agreement_from_answers():
    import pytest

    from servebench.quality import merge

    def check(name, answers):
        return {"n": 3, "seed": 7, "endpoints": {name: {"quant": name, "accuracy": 0.0, "by_kind": {}}},
                "answers": {name: answers}, "agreement": {}}

    merged = merge(merge(check("fp16", [1, 2, 3]), check("awq", [1, 2, 4])), check("q4", [1, 5, 4]))
    assert set(merged["endpoints"]) == {"fp16", "awq", "q4"}
    assert merged["agreement"] == {"fp16 vs awq": 2 / 3, "fp16 vs q4": 1 / 3, "awq vs q4": 2 / 3}
    with pytest.raises(ValueError):
        merge(check("fp16", [1, 2, 3]), {**check("awq", [1, 2, 4]), "seed": 8})
