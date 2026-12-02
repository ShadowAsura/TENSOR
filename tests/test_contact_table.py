"""
The contact table: which contacts in other cells are alive, and when to ask for more.
"""

import pytest

from torchsched.membership.contacts import ContactTable
from torchsched.types.models import Member

CELL = {"a": 0, "b": 1, "c": 2, "d": 3}


def cell_of(node_id):
    return CELL[node_id[0]]


def table(**changes):
    options = dict(
        me="a1", linked=[1, 2], cell_of=cell_of, target=2,
        initial=["b1", "b2", "c1", "d1"], drop_after=2, retry=2, retry_max=8,
    )
    return ContactTable(**{**options, **changes})


def members(*ids):
    return [Member(i, boot=0, address=f"http://{i}") for i in ids]


def test_initial_contacts_are_trusted_but_only_in_linked_cells():
    contacts = table()
    assert contacts.links() == {"b1", "b2", "c1"}  # d1 is not linked
    assert contacts.count(1) == 2 and contacts.count(3) == 0
    assert [m.node_id for m in contacts.known(1)] == ["b1", "b2"]


def test_probing_goes_round_robin_and_stops_when_there_are_none():
    contacts = table()
    assert [contacts.probe_next() for _ in range(6)] == ["b1", "b2", "c1", "b1", "b2", "c1"]
    assert table(initial=[]).probe_next() is None


def test_a_missed_probe_hides_a_contact_and_an_answer_restores_it():
    contacts = table()
    assert contacts.missed("b1") is False
    assert "b1" not in contacts.links() and contacts.count(1) == 2  # held, not used
    contacts.acked("b1")
    assert "b1" in contacts.links()


def test_enough_missed_probes_drop_a_contact_and_remember_it_as_dead():
    contacts = table()
    contacts.missed("b1")
    assert contacts.missed("b1") is True
    assert contacts.count(1) == 1 and "b1" not in contacts.links()
    assert contacts.take_dead(1) == ("b1",)
    assert contacts.take_dead(1) == ()  # reported once
    assert contacts.missed("b9") is False and contacts.missed("b1") is False  # unknown or gone


def test_adopted_contacts_count_as_links_only_after_an_answer():
    contacts = table()
    contacts.missed("b1"), contacts.missed("b1")
    assert contacts.adopt(1, members("b3", "b4")) == ["b3"]  # one slot free
    assert "b3" not in contacts.links() and contacts.count(1) == 2
    contacts.acked("b3")
    assert "b3" in contacts.links()
    assert contacts.address_of("b3") == "http://b3"
    assert contacts.address_of("zz") is None


def test_adopt_ignores_me_duplicates_other_cells_and_unlinked_cells():
    contacts = table(initial=[])
    assert contacts.adopt(1, members("a1", "c9", "b1", "b1", "b2", "b3")) == ["b1", "b2"]
    assert contacts.adopt(3, members("d1")) == []  # not a linked cell
    assert contacts.adopt(2, []) == []


def test_asking_backs_off_until_someone_new_turns_up():
    contacts = table(initial=["b1"])  # one short in cell 1, and none in cell 2
    assert contacts.due(0) == [1, 2]
    assert contacts.asked(1, 0) == 1
    assert contacts.due(1) == [2] and contacts.due(2) == [1, 2]  # waits 2 ticks
    assert contacts.asked(1, 2) == 2
    assert 1 not in contacts.due(5) and 1 in contacts.due(6)  # then 4
    contacts.asked(1, 6), contacts.asked(1, 14), contacts.asked(1, 22)
    assert 1 not in contacts.due(29) and 1 in contacts.due(30)  # capped at retry_max=8
    assert contacts.adopt(1, members("b2")) == ["b2"]
    assert 1 not in contacts.due(0) or contacts.count(1) < 2  # full: nothing to ask
    assert contacts.count(1) == 2


def test_a_full_cell_is_not_asked_about_and_new_contacts_reset_the_wait():
    contacts = table(initial=["b1"], target=3)
    contacts.asked(1, 0), contacts.asked(1, 2), contacts.asked(1, 6)
    assert 1 not in contacts.due(7)
    contacts.adopt(1, members("b2"))  # someone new, still short
    assert 1 in contacts.due(7)
    assert table(target=1).due(0) == []


@pytest.mark.parametrize("change", [{"target": 0}, {"drop_after": 0}, {"retry": 0}, {"retry_max": 1}])
def test_settings_are_checked(change):
    with pytest.raises(ValueError, match="invalid contact settings"):
        table(**change)
