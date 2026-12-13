import pytest
from nclm.memory.working.buffer import WorkingMemory

def test_working_memory_is_bounded_and_latest_wins():
    memory=WorkingMemory(capacity=2)
    memory.add("x",1); memory.add("y",2); memory.add("x",3)
    assert len(memory)==2
    assert memory.get_latest("x")==3
    assert memory.get_latest("y")==2

def test_working_memory_rejects_bad_capacity():
    with pytest.raises(ValueError): WorkingMemory(0)
