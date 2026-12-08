import re
from pydantic import BaseModel, Field, field_validator, model_validator


class Task(BaseModel):
    id: str
    name: str = Field(min_length=3)
    component: str
    depends_on: list[str] = []
    needs_customer_approval: bool = False
    source_quote: str = ""
    status: str = "PENDING"
    # Set by our code after parsing, never trusted from the LLM.
    quote_verified: bool = False

    @field_validator("id")
    @classmethod
    def _id_format(cls, v: str) -> str:
        if not re.fullmatch(r"TASK-\d{3}", v):
            raise ValueError("task id must look like TASK-001")
        return v


class SowAnalysis(BaseModel):
    project: str
    tasks: list[Task] = Field(min_length=1)
    required_components: list[str] = []
    deliverables: list[str] = []
    missing_information: list[str] = []

    @model_validator(mode="after")
    def _check_dependencies(self):
        ids = [t.id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate task ids")
        known = set(ids)
        graph = {t.id: t.depends_on for t in self.tasks}
        for tid, deps in graph.items():
            for d in deps:
                if d not in known:
                    raise ValueError(f"{tid} depends on unknown task {d}")
                if d == tid:
                    raise ValueError(f"{tid} depends on itself")
        # detect cycles
        state: dict[str, int] = {}

        def visit(n: str) -> None:
            if state.get(n) == 1:
                raise ValueError("circular task dependency")
            if state.get(n) == 2:
                return
            state[n] = 1
            for d in graph[n]:
                visit(d)
            state[n] = 2

        for n in graph:
            visit(n)
        return self