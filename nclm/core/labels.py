SHAPE_LABELS = ("circle", "square", "triangle", "rectangle", "star")
LETTER_LABELS = ("A", "B", "C", "D", "E")
ALL_LABELS = SHAPE_LABELS + LETTER_LABELS
LABEL_TO_CATEGORY = {**{x: "shape" for x in SHAPE_LABELS}, **{x: "letter" for x in LETTER_LABELS}}
