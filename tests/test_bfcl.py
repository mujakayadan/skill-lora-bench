"""Offline deterministic unit tests for the BFCL v3 external benchmark adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skill_lora_bench.bfcl import (
    BFCLCase,
    BFCLGroundTruthCall,
    BFCLRouteResult,
    BFCLToolSchema,
    bfcl_cases_to_eval_bundle,
    evaluate_bfcl_case,
    infer_bfcl_category,
    load_bfcl_cases,
    parse_bfcl_response,
    run_bfcl_eval,
)
from skill_lora_bench.inference import InferenceRequest, MockInferenceTransport
from skill_lora_bench.models import SchemaValidationError


def _sample_bfcl_records() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build realistic BFCL v3 question + possible_answer fixtures."""
    weather_fn = {
        "name": "get_weather",
        "description": "Retrieve current weather for a city.",
        "parameters": {
            "type": "dict",
            "properties": {
                "location": {"type": "string", "description": "City and state"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    }
    stock_fn = {
        "name": "get_stock_price",
        "description": "Fetch latest stock quote for a ticker symbol.",
        "parameters": {
            "type": "dict",
            "properties": {
                "ticker": {"type": "string", "description": "Stock ticker symbol"},
                "include_extended": {"type": "boolean"},
            },
            "required": ["ticker"],
        },
    }
    calc_fn = {
        "name": "calculate_mortgage",
        "description": "Compute monthly mortgage payment.",
        "parameters": {
            "type": "dict",
            "properties": {
                "principal": {"type": "float"},
                "annual_rate": {"type": "float"},
                "years": {"type": "integer"},
            },
            "required": ["principal", "annual_rate", "years"],
        },
    }

    questions: list[dict[str, object]] = [
        {
            "id": "multiple_0",
            "question": [[{"role": "user", "content": "What is the weather in Boston, MA?"}]],
            "function": [weather_fn, stock_fn, calc_fn],
        },
        {
            "id": "parallel_0",
            "question": [
                [
                    {
                        "role": "user",
                        "content": "Check the weather in Seattle, WA and get the NVDA stock price.",
                    }
                ]
            ],
            "function": [weather_fn, stock_fn],
        },
        {
            "id": "live_multiple_0",
            "question": [
                [
                    {
                        "role": "user",
                        "content": "Calculate the mortgage for $400000 at 6.5% over 30 years.",
                    }
                ]
            ],
            "function": [
                {"type": "function", "function": weather_fn},
                {"type": "function", "function": calc_fn},
            ],
        },
        {
            "id": "irrelevance_0",
            "question": [[{"role": "user", "content": "Who won the 1998 FIFA World Cup?"}]],
            "function": [weather_fn, stock_fn],
        },
        {
            "id": "live_irrelevance_0",
            "question": [[{"role": "user", "content": "Translate 'good morning' into Japanese."}]],
            "function": [calc_fn],
        },
    ]

    ground_truths: list[dict[str, object]] = [
        {
            "id": "multiple_0",
            "ground_truth": [
                {"get_weather": {"location": ["Boston, MA", "Boston"], "unit": ["celsius", ""]}}
            ],
        },
        {
            "id": "parallel_0",
            "ground_truth": [
                {"get_weather": {"location": ["Seattle, WA", "Seattle"]}},
                {"get_stock_price": {"ticker": ["NVDA"], "include_extended": [False, ""]}},
            ],
        },
        {
            "id": "live_multiple_0",
            "ground_truth": [
                {
                    "calculate_mortgage": {
                        "principal": [400000, 400000.0],
                        "annual_rate": [6.5],
                        "years": [30],
                    }
                }
            ],
        },
        {
            "id": "irrelevance_0",
            "ground_truth": [],
        },
        {
            "id": "live_irrelevance_0",
            "ground_truth": [],
        },
    ]
    return questions, ground_truths


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_infer_bfcl_category() -> None:
    assert infer_bfcl_category("multiple_12") == "multiple"
    assert infer_bfcl_category("live_parallel_multiple_3") == "live_parallel_multiple"
    assert infer_bfcl_category("live_irrelevance_7") == "live_irrelevance"
    assert infer_bfcl_category("custom_0", explicit_category="Parallel") == "parallel"


def test_load_bfcl_jsonl_and_convert_to_eval_bundle(tmp_path: Path) -> None:
    questions, gts = _sample_bfcl_records()
    q_path = _write_jsonl(tmp_path / "bfcl_questions.jsonl", questions)
    gt_path = _write_jsonl(tmp_path / "bfcl_gt.jsonl", gts)

    cases = load_bfcl_cases(q_path, ground_truth_path=gt_path)
    assert len(cases) == 5
    assert [c.category for c in cases] == [
        "multiple",
        "parallel",
        "live_multiple",
        "irrelevance",
        "live_irrelevance",
    ]
    assert cases[0].tools[0].parameters["type"] == "object"
    assert cases[3].is_irrelevance is True
    assert cases[4].is_irrelevance is True

    eval_cases, schemas_by_case = bfcl_cases_to_eval_bundle(cases)
    assert len(eval_cases) == 5
    assert eval_cases[0].case_id == "multiple_0"
    assert eval_cases[0].expected_tools == ("get_weather",)
    assert eval_cases[1].expected_tools == ("get_weather", "get_stock_price")
    assert eval_cases[3].expected_tools == ()
    assert eval_cases[3].metadata["is_irrelevance"] == "true"
    assert schemas_by_case["multiple_0"][0]["type"] == "function"

    # Category filter
    filtered = load_bfcl_cases(
        q_path, ground_truth_path=gt_path, categories=["parallel", "irrelevance"]
    )
    assert [c.case_id for c in filtered] == ["parallel_0", "irrelevance_0"]


def test_load_bfcl_inline_json_and_validation(tmp_path: Path) -> None:
    inline = [
        {
            "id": "simple_1",
            "prompt": "Compute sqrt(16).",
            "function": [
                {
                    "name": "math.sqrt",
                    "description": "Square root",
                    "parameters": {"type": "object", "properties": {"x": {"type": "number"}}},
                }
            ],
            "ground_truth": ["math.sqrt(x=16)"],
        }
    ]
    json_path = tmp_path / "inline.json"
    json_path.write_text(json.dumps(inline), encoding="utf-8")

    cases = load_bfcl_cases(json_path)
    assert len(cases) == 1
    assert cases[0].ground_truth[0].name == "math.sqrt"
    assert cases[0].ground_truth[0].arguments == {"x": (16,)}

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps([{"question": "missing id"}]), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_bfcl_cases(bad_path)


def test_parse_bfcl_response_formats() -> None:
    # Python call list
    calls, err = parse_bfcl_response("[get_weather(location='Boston, MA', unit='celsius')]")
    assert not err
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"location": "Boston, MA", "unit": "celsius"}

    # Qwen/Hermes <tool_call> tags
    tagged = '<tool_call>{"name": "get_stock_price", "arguments": {"ticker": "NVDA"}}</tool_call>'
    calls, err = parse_bfcl_response(tagged)
    assert not err
    assert calls[0].name == "get_stock_price"
    assert calls[0].arguments == {"ticker": "NVDA"}

    # Markdown code fence with JSON array
    fenced = '```json\n[{"name": "get_weather", "arguments": {"location": "Seattle"}}]\n```'
    calls, err = parse_bfcl_response(fenced)
    assert not err
    assert calls[0].arguments == {"location": "Seattle"}

    # Abstention prose and empty list
    calls, err = parse_bfcl_response("[]")
    assert not err
    assert calls == []

    calls, err = parse_bfcl_response("None of the available tools can answer this question.")
    assert not err
    assert calls == []

    # Malformed tool call
    calls, err = parse_bfcl_response('{"name": "get_weather", "arguments": {bad json')
    assert err
    assert calls == []


def test_evaluate_bfcl_case_ast_and_irrelevance(tmp_path: Path) -> None:
    questions, gts = _sample_bfcl_records()
    cases = load_bfcl_cases(
        _write_jsonl(tmp_path / "q.jsonl", questions),
        ground_truth_path=_write_jsonl(tmp_path / "gt.jsonl", gts),
    )
    multiple_case, parallel_case, live_case, irrel_case, _ = cases

    # Optional argument omitted ("unit" accepts "") -> pass
    res = evaluate_bfcl_case(multiple_case, "get_weather(location='Boston')")
    assert res.passed is True
    assert res.failure_category is None
    assert res.tool_f1 == 1.0

    # Parallel calls in reversed order -> pass
    res_par = evaluate_bfcl_case(
        parallel_case,
        "[get_stock_price(ticker='NVDA'), get_weather(location='Seattle, WA')]",
    )
    assert res_par.passed is True
    assert res_par.tool_f1 == 1.0

    # Numeric int/float equivalence -> pass
    res_live = evaluate_bfcl_case(
        live_case,
        '{"name": "calculate_mortgage", "arguments": {"principal": 400000.0, "annual_rate": 6.5, "years": 30}}',
    )
    assert res_live.passed is True

    # Strict bool vs int check (True != 1) -> bad_args
    bool_case = BFCLCase(
        case_id="simple_bool",
        category="simple",
        prompt="Get NVDA with extended hours.",
        tools=parallel_case.tools,
        ground_truth=(
            BFCLGroundTruthCall(
                name="get_stock_price",
                arguments={"ticker": ("NVDA",), "include_extended": (True,)},
            ),
        ),
    )
    res_bool = evaluate_bfcl_case(
        bool_case,
        '{"name": "get_stock_price", "arguments": {"ticker": "NVDA", "include_extended": 1}}',
    )
    assert res_bool.passed is False
    assert res_bool.failure_category == "bad_args"

    # Wrong tool
    res_wrong = evaluate_bfcl_case(multiple_case, "get_stock_price(ticker='BOS')")
    assert res_wrong.passed is False
    assert res_wrong.failure_category == "wrong_tool"

    # Missing tool on parallel task
    res_missing = evaluate_bfcl_case(parallel_case, "get_weather(location='Seattle')")
    assert res_missing.passed is False
    assert res_missing.failure_category == "missing_tool"
    assert pytest.approx(res_missing.tool_precision) == 1.0
    assert pytest.approx(res_missing.tool_recall) == 0.5

    # Extra tool
    res_extra = evaluate_bfcl_case(
        multiple_case,
        "[get_weather(location='Boston'), get_stock_price(ticker='AAPL')]",
    )
    assert res_extra.passed is False
    assert res_extra.failure_category == "extra_tool"

    # Parse error / empty
    res_empty = evaluate_bfcl_case(multiple_case, "")
    assert res_empty.passed is False
    assert res_empty.failure_category == "parse_or_empty"

    # Irrelevance abstention pass & fail
    res_abs_ok = evaluate_bfcl_case(irrel_case, "[]")
    assert res_abs_ok.passed is True
    assert res_abs_ok.abstained is True

    res_abs_prose = evaluate_bfcl_case(
        irrel_case,
        "I cannot answer this because no sports trivia tool is available.",
    )
    assert res_abs_prose.passed is True
    assert res_abs_prose.abstained is True

    res_abs_fail = evaluate_bfcl_case(irrel_case, "get_weather(location='Paris')")
    assert res_abs_fail.passed is False
    assert res_abs_fail.abstained is False
    assert res_abs_fail.failure_category == "extra_tool"


def test_run_bfcl_eval_with_mock_client_and_router(tmp_path: Path) -> None:
    questions, gts = _sample_bfcl_records()
    cases = load_bfcl_cases(
        _write_jsonl(tmp_path / "q.jsonl", questions),
        ground_truth_path=_write_jsonl(tmp_path / "gt.jsonl", gts),
    )

    def mock_handler(req: InferenceRequest) -> str:
        prompt = req.user_prompt
        if "Boston" in prompt:
            if "get_weather" in req.system_prompt:
                return "get_weather(location='Boston, MA', unit='celsius')"
            return "[]"
        if "Seattle" in prompt:
            return "[get_weather(location='Seattle, WA'), get_stock_price(ticker='NVDA')]"
        if "mortgage" in prompt:
            return "calculate_mortgage(principal=400000, annual_rate=6.5, years=30)"
        return "[]"

    client = MockInferenceTransport(handler=mock_handler)

    # Full-prompt baseline (no router)
    out_dir = tmp_path / "baseline_out"
    baseline = run_bfcl_eval(
        cases,
        client,
        model="qwen3-8b-mock",
        seeds=(0, 1),
        arm="full-prompt",
        run_id="bfcl-test-run",
        output_dir=out_dir,
    )

    assert baseline["num_cases"] == 5
    assert baseline["num_traces"] == 10
    overall = baseline["overall"]
    assert isinstance(overall, dict)
    assert overall["pass_rate"] == 1.0
    assert overall["irrelevance_abstention_rate"] == 1.0
    assert (out_dir / "bfcl_results.json").exists()
    assert (out_dir / "bfcl_traces.jsonl").exists()

    categories = baseline["categories"]
    assert isinstance(categories, dict)
    assert set(categories.keys()) == {
        "irrelevance",
        "live_irrelevance",
        "live_multiple",
        "multiple",
        "parallel",
    }

    # Routed run where router drops get_weather on multiple_0 (router_miss)
    # and flags policy_violation on live_irrelevance_0
    def custom_router(case: BFCLCase) -> BFCLRouteResult:
        if case.case_id == "multiple_0":
            kept = tuple(t for t in case.tools if t.name != "get_weather")
            return BFCLRouteResult(
                selected_tools=kept,
                router_latency_ms=1.75,
                selected_experts=("finance",),
            )
        if case.case_id == "live_irrelevance_0":
            return BFCLRouteResult(
                selected_tools=(),
                router_latency_ms=0.8,
                policy_violation=True,
            )
        return BFCLRouteResult(
            selected_tools=case.tools[:2],
            router_latency_ms=1.25,
            selected_experts=("general",),
        )

    routed = run_bfcl_eval(
        cases,
        client,
        model="qwen3-8b-mock",
        seeds=(0,),
        arm="moe-lora-hybrid",
        router=custom_router,
    )
    traces = routed["traces"]
    assert isinstance(traces, list)
    by_id = {t["case_id"]: t for t in traces}
    assert by_id["multiple_0"]["passed"] is False
    assert by_id["multiple_0"]["failure_category"] == "router_miss"
    assert by_id["multiple_0"]["router_latency_ms"] == 1.75
    assert by_id["live_irrelevance_0"]["passed"] is False
    assert by_id["live_irrelevance_0"]["failure_category"] == "policy_violation"
    assert by_id["parallel_0"]["passed"] is True
    assert by_id["parallel_0"]["routing"]["routing_recall"] == 1.0

    # Also verify sequence-of-tool-names router callback
    name_routed = run_bfcl_eval(
        [cases[0]],
        client,
        model="qwen3-8b-mock",
        seeds=(0,),
        arm="rag-bm25",
        router=lambda c: ["get_weather"],
    )
    name_traces = name_routed["traces"]
    baseline_traces = baseline["traces"]
    assert isinstance(name_traces, list)
    assert isinstance(baseline_traces, list)
    ntrace = name_traces[0]
    btrace = baseline_traces[0]
    assert ntrace["passed"] is True
    assert ntrace["routed_tools"] == ["get_weather"]
    assert ntrace["input_tokens"] < btrace["input_tokens"]


def test_tool_schema_validation_errors() -> None:
    with pytest.raises(SchemaValidationError):
        BFCLToolSchema.from_dict({"description": "missing name"})
