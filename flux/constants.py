"""Fixed active-pair bank selected for the final SPoC method."""

PAIR_BANK = (0, 1, 2, 3, 5, 6, 7, 8, 9, 27)
GROUP_ORDER = ("g0", "g1", "g2", "g3")
GROUP_TO_PAIRS = {
    "g0": (0, 1),
    "g1": (2, 3, 5),
    "g2": (6, 7, 8, 9),
    "g3": (27,),
}
