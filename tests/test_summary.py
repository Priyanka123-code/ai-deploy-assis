from app.agents.summary import build_summary
from app.schemas.sow import SowAnalysis


def _analysis(**over):
    data = {
        "project": "Veeam Deployment",
        "tasks": [
            {"id": "TASK-001", "name": "Install server", "component": "Server",
             "depends_on": ["TASK-002"], "quote_verified": True},
            {"id": "TASK-002", "name": "Prepare Windows host", "component": "Host", "quote_verified": True},
            {"id": "TASK-003", "name": "Approve schedule", "component": "Jobs",
             "needs_customer_approval": True, "depends_on": ["TASK-001"], "quote_verified": False},
        ],
        "missing_information": ["Veeam version not stated"],
    }
    data.update(over)
    return SowAnalysis.model_validate(data)


def test_order_respects_dependencies():
    order = [t["id"] for t in build_summary(_analysis())["suggested_order"]]
    assert order == ["TASK-002", "TASK-001", "TASK-003"]


def test_flags_and_lists():
    s = build_summary(_analysis())
    assert [t["id"] for t in s["needs_engineer_check"]] == ["TASK-003"]
    assert [t["id"] for t in s["needs_customer_approval"]] == ["TASK-003"]
    assert s["missing_information"] == ["Veeam version not stated"]
    assert s["task_count"] == 3