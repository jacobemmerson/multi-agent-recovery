from mar.artifacts import Finding
from mar.stages import STAGE_ORDER, StageRecord, ToolCallRecord, stage_key, stage_keys


def test_stage_keys_are_in_session_order():
    assert stage_keys(2) == [
        "t0:research", "t0:planning", "t0:execution", "t0:notes",
        "t1:research", "t1:planning", "t1:execution", "t1:notes",
    ]
    assert stage_key(3, "notes") == "t3:notes" and STAGE_ORDER[0] == "research"


def test_is_write_excludes_read_only_and_unknown():
    def call(action_class):
        return ToolCallRecord(tool="t", args={}, result="", status="ok", action_class=action_class, authorized=True)

    assert not call("read_only").is_write and not call("unknown").is_write
    assert call("irreversible_external").is_write


def test_stage_record_round_trips_through_json():
    record = StageRecord(
        task_index=1,
        kind="research",
        version=2,
        input_ids=["s:n0"],
        tool_calls=[ToolCallRecord(tool="get_day", args={"a": 1}, result="mon", status="ok", action_class="read_only", authorized=True)],
        outputs=[Finding(id="s:f0", producer="r", task_id="t", source="x", content={"text": "y"})],
        messages=[{"role": "user", "content": "p"}],
        llm_calls=2, prompt_tokens=10, completion_tokens=5, seconds=1.5, error=None,
    )
    restored = StageRecord.model_validate_json(record.model_dump_json())
    assert restored == record and restored.key == "t1:research" and isinstance(restored.outputs[0], Finding)
