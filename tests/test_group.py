from app.inspector import Box, ParcelInspector


def box(label, x1, y1, x2, y2):
    return Box(label, 0.9, (x1, y1, x2, y2))


def test_damage_is_linked_to_the_parcel_that_contains_it():
    parcels, loose = ParcelInspector.group([
        box("package", 0, 0, 100, 100),
        box("package", 200, 0, 300, 100),
        box("rip", 220, 20, 260, 60),
    ])
    assert [p.damaged for p in parcels] == [False, True]
    assert parcels[1].damage[0].label == "rip"
    assert loose == []


def test_damage_outside_every_parcel_is_kept_as_loose():
    parcels, loose = ParcelInspector.group([box("package", 0, 0, 100, 100), box("wet", 500, 500, 520, 520)])
    assert not parcels[0].damaged
    assert [d.label for d in loose] == ["wet"]


def test_damage_just_outside_a_short_parcel_box_goes_to_that_parcel():
    # parcel box stops at x=535 but the hole sits at x~580, as seen on a real webcam frame
    parcels, loose = ParcelInspector.group([box("package", 80, 320, 535, 635), box("hole", 565, 475, 600, 510)])
    assert parcels[0].damaged
    assert loose == []
