from app.integrations.google.places.schemas import PlaceCoordinate
from app.place_selections import PlaceSelections


def test_selection_capability_is_bounded_to_observed_places_conversation_and_time():
    now = 100.0
    selections = PlaceSelections(clock=lambda: now)
    token = selections.issue("conversation-a", ("observed",))
    assert token is not None
    assert selections.permits(token, "conversation-a", "observed")
    assert not selections.permits(token, "conversation-a", "forged")
    assert not selections.permits(token, "conversation-b", "observed")
    assert not selections.permits("forged", "conversation-a", "observed")
    now += 301
    assert not selections.permits(token, "conversation-a", "observed")
    assert selections.issue("conversation-a", ()) is None


def test_coordinates_are_scoped_to_observed_places_and_expire():
    now = 100.0
    selections = PlaceSelections(clock=lambda: now)
    coordinate = PlaceCoordinate(latitude=24.86, longitude=67)
    token = selections.issue(
        "conversation-a",
        ("observed",),
        {"observed": coordinate},
        {"observed": "Masjid Quba"},
    )
    assert token is not None
    assert selections.coordinate(token, "conversation-a", "observed") == coordinate
    assert selections.coordinate(token, "conversation-b", "observed") is None
    assert selections.coordinate(token, "conversation-a", "other") is None
    assert selections.matches_anchor(token, "conversation-a", "observed", "Masjid Quba, Karachi")
    assert selections.matches_anchor(token, "conversation-a", "observed", "this place")
    assert not selections.matches_anchor(token, "conversation-a", "observed", "Another Mosque")
    assert not selections.matches_anchor(token, "conversation-b", "observed", "Masjid Quba")
    now += 301
    assert selections.coordinate(token, "conversation-a", "observed") is None
