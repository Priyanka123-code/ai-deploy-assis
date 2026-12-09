from app.schemas.sow import SowAnalysis


def _order(analysis: SowAnalysis) -> list[str]:
    """Task ids in an order where every task comes after the tasks it depends on."""
    remaining = {t.id: set(t.depends_on) for t in analysis.tasks}
    ordered: list[str] = []
    while remaining:
        ready = sorted(i for i, deps in remaining.items() if not deps)
        # SowAnalysis already rejects cycles, so ready is never empty here.
        ordered.extend(ready)
        for i in ready:
            del remaining[i]
        for deps in remaining.values():
            deps.difference_update(ready)
    return ordered


def build_summary(analysis: SowAnalysis) -> dict:
    names = {t.id: t.name for t in analysis.tasks}
    return {
        "project": analysis.project,
        "task_count": len(analysis.tasks),
        "suggested_order": [{"id": i, "name": names[i]} for i in _order(analysis)],
        "needs_engineer_check": [
            {"id": t.id, "name": t.name, "reason": "source quote not found in the SOW text"}
            for t in analysis.tasks
            if not t.quote_verified
        ],
        "needs_customer_approval": [
            {"id": t.id, "name": t.name} for t in analysis.tasks if t.needs_customer_approval
        ],
        "missing_information": analysis.missing_information,
        "required_components": analysis.required_components,
        "deliverables": analysis.deliverables,
    }