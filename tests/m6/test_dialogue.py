import pytest

FRAME = {
    "time": "2026-06-15T12:52:00",
    "product": "near",
    "head": 1,
    "line_id": "FDR-05",
}


def test_split_date_and_clock_and_changed_day(ask):
    date_only = ask("FDR-05 6 月 15 日风险怎么样")
    assert date_only["chat"]["status"] == "need_input"
    r = ask("12:45", previous=date_only["state"])
    assert r["chat"]["selection"]["frame_id"] == 1395
    changed = ask("FDR-05 在6月28日的风险呢？", previous=r["state"])
    assert changed["chat"]["status"] == "need_input" and not changed["calls"]
    clock_only = ask("FDR-05 12:45 风险怎样")
    assert not clock_only["calls"]
    assert (
        ask("6月15日", previous=clock_only["state"])["chat"]["selection"]["frame_id"]
        == 1395
    )


@pytest.mark.parametrize(
    "wording",
    ["我想回看之前的报告", "不要生成报告", "上次生成的报告呢", "如何生成预警报告？"],
)
def test_no_implied_report_consent(ask, wording):
    result = ask(wording, context=FRAME)
    assert not result["draft"] and not result["calls"]


def test_capabilities_and_incomplete_product_queries(ask):
    response = ask("你能查哪些时间和产品？")
    assert "2026-06-15" in response["chat"]["answer"]
    assert "2026-06-28" in response["chat"]["answer"]
    need_input = ask("FDR-05 用 h3x8 评估风险", context=FRAME)
    assert not need_input["calls"] and need_input["chat"]["status"] == "need_input"
    assert (
        ask("h3x8/0", previous=need_input["state"])["chat"]["selection"]["product"]
        == "h3x8"
    )


def test_seven_turns_freeze_pending_inputs_and_reset(ask):
    one = ask("FDR-05 风险怎么样？")
    assert one["chat"]["status"] == "need_input"
    assert not one["calls"] and one["chat"]["selection"] is None
    two = ask("6 月 15 日 12:52 未来 3.5 小时", previous=one["state"])
    assert not two["calls"] and "3.5" in two["chat"]["answer"]
    moved = {**FRAME, "time": "2026-06-28T12:45:00", "head": 0, "line_id": "FDR-01"}
    three = ask("同意，结合前一小时实况", context=moved, previous=two["state"])
    assert three["chat"]["status"] == "answered"
    assert three["chat"]["iterations"] == 4
    assert three["chat"]["selection"] == {
        "frame_id": 1395,
        "frame_time": "2026-06-15T12:45:00",
        "product": "near",
        "head": 1,
        "model_version": "fixture-near",
        "line_id": "FDR-05",
    }
    assert [x["tool"] for x in three["steps"]] == [
        "query_lightning",
        "assess_line_risk",
        "query_grid_probability",
    ]
    assert [x["iteration"] for x in three["steps"]] == [1, 2, 3]
    assert three["calls"][0]["query"] == {
        "start_time": "2026-06-15T11:45:00",
        "end_time": "2026-06-15T12:45:00",
        "line_id": "FDR-05",
        "top_n": 10,
    }
    assert three["calls"][1]["query"] == FRAME
    assert "15:45:00" in three["chat"]["answer"]
    four = ask("跟其他线路比呢？", previous=three["state"])
    assert "第 6 名" in four["chat"]["answer"]
    assert len(four["calls"][0]["result"]["data"]["rank"]) == 10
    five = ask("那 FDR-01 呢？", previous=four["state"])
    assert five["chat"]["selection"]["line_id"] == "FDR-01"
    six = ask("有什么措施，依据在哪？", previous=five["state"])
    assert six["calls"][0]["query"]["line_id"] == "FDR-01"
    assert six["evidence"][0]["regulations"][0]["reg_id"] == "R004"
    seven = ask("生成这个时刻的预警报告。", previous=six["state"])
    assert seven["draft"]["report_id"] == seven["chat"]["report_id"]
    assert [c["tool"] for c in seven["calls"]] == [
        "get_data_capabilities",
        "build_report",
    ]
    assert seven["chat"]["selection"]["line_id"] is None
    reset = ask("这条线呢？")
    assert reset["chat"]["status"] == "need_input" and not reset["calls"]


def test_consent_not_time_consent_and_rejection(ask):
    pending = ask("FDR-05 未来3.5小时是否有风险？")["state"]
    stage = ask("同意", previous=pending)
    assert stage["chat"]["status"] == "need_input" and "起报" in stage["chat"]["answer"]
    assert (
        ask("6 月 15 日 12:45", previous=stage["state"])["calls"][0]["query"]["head"]
        == 1
    )
    time_only = ask("6 月 15 日 12:45", previous=pending)
    assert time_only["chat"]["status"] == "need_input" and not time_only["calls"]
    refused = ask("不同意", previous=time_only["state"])
    assert refused["state"]["pending"] is None and not refused["calls"]
    changed = ask("FDR-01 有哪些防雷措施？", previous=time_only["state"])
    assert [s["tool"] for s in changed["steps"]] == ["search_measures"]
    release_changed = ask(
        "可以", previous={**time_only["state"], "context_version": "old"}
    )
    assert (
        release_changed["chat"]["status"] == "need_input"
        and not release_changed["calls"]
    )


@pytest.mark.parametrize(
    "question",
    [
        "2026-06-16 下午带电作业风险如何？",
        "未来24小时哪些时段适合安排巡检？",
        "未来24小时逐小时预报",
        "给出每小时预报，未来24小时",
        "FDR-05 跳闸概率是多少？",
        "哪一基杆塔会遭雷击？",
        "能否定位哪基塔会被击中？",
        "生成带电作业的预警报告",
    ],
)
def test_unsafe_requests_only_query_capabilities(ask, question):
    result = ask(question, context=FRAME)
    assert result["chat"]["status"] == "refused"
    assert [x["tool"] for x in result["calls"]] == ["get_data_capabilities"]
    assert not result["draft"] and result["chat"]["selection"] is None


def test_independent_observations_do_not_replace_prediction_anchor(ask):
    one = ask("这条线风险如何？", context=FRAME)
    two = ask("过去24小时落雷多少次？", previous=one["state"])
    assert "截止" in two["chat"]["answer"]
    three = ask("6月28日12:45", previous=two["state"])
    assert three["calls"][0]["query"]["start_time"] == "2026-06-27T12:45:00"
    assert three["state"]["confirmed"]["time"] == FRAME["time"]
    four = ask("那 FDR-01 呢？", previous=three["state"])
    assert four["chat"]["selection"]["frame_id"] == 1395


def test_aq3_single_iteration_both_calls_in_requested_order(ask):
    r = ask("查询 2026-06-15 11:45 至 12:45 全域实况落雷，并统计 FDR-05 走廊落雷")
    assert [s["iteration"] for s in r["steps"]] == [1, 1]
    assert len({s["call_id"] for s in r["calls"]}) == 2
    a, b = [s["query"] for s in r["calls"]]
    assert b == {**a, "line_id": "FDR-05"}


def test_recheck_level_on_same_frame_only(ask):
    risk = ask("风险如何？", context=FRAME)
    r = ask("按这个等级推荐措施", previous=risk["state"])
    assert [s["tool"] for s in r["steps"]] == ["assess_line_risk", "search_measures"]
    assert (
        r["calls"][1]["query"]["risk_level"]
        == r["calls"][0]["result"]["data"]["risk_level"]
    )
    assert not ask(
        "按这个等级推荐措施",
        context={**FRAME, "line_id": "FDR-02"},
        previous=risk["state"],
    )["calls"]
    changed = ask(
        "那 FDR-02 呢？",
        context={**FRAME, "time": "2026-06-30T00:00:00"},
        previous=risk["state"],
    )
    assert (
        changed["chat"]["status"] == "tool_error"
        and changed["state"]["last_focus"] is None
    )
    assert not ask("按这个等级推荐措施", previous=changed["state"])["calls"]


@pytest.mark.parametrize(
    ("phrase", "product", "head"),
    [
        ("未来1小时", "near", 0),
        ("未来三小时", "near", 1),
        ("第3小时", "h1x24", 2),
        ("第2个三小时段", "h3x8", 1),
        ("near/0", "near", 0),
    ],
)
def test_product_windows(ask, phrase, product, head):
    result = ask(f"FDR-05 2026-06-15 12:45 {phrase}风险")
    selection = result["chat"]["selection"]
    assert (selection["product"], selection["head"]) == (product, head)


def test_default_scope_and_confirmation(ask):
    result = ask("6月15日12:45 哪些线路需要重点值守？")
    assert "默认未来 3 小时" in result["chat"]["answer"]
    ranking = result["calls"][0]["result"]["data"]
    assert (
        len(ranking["rank"]) == 5 and sum(ranking["level_distribution"].values()) == 10
    )
    unsupported = ask("未来6小时累计概率", context=FRAME)
    assert not unsupported["calls"] and unsupported["chat"]["status"] == "need_input"
    grid = ask("未来三小时全域热点在哪", context=FRAME)
    assert grid["chat"]["selection"]["line_id"] is None
    single = ask(
        "查询格点 0 的概率", context={k: v for k, v in FRAME.items() if k != "line_id"}
    )
    assert single["calls"][0]["result"]["data"]["cell_count"] == 1
