"""Hand-labelled catalogue queries. Expected IDs are relevant records."""

SOFAS = ["SF001", "SF002", "SF003", "SF004", "SF005", "SF006"]
BEDS = ["BD001", "BD002", "BD003", "BD004", "BD005"]
CHAIRS = ["CH001", "CH002", "CH003", "CH004", "CH005"]
TABLES = ["DT001", "DT002", "DT003", "DT004"]
WARDROBES = ["WR001", "WR002", "WR003", "WR004"]
DESKS = ["ST001", "ST002", "ST003", "ST004", "ST005"]

CASES = [
    ("sofa venum", SOFAS), ("show me sofas", SOFAS),
    ("20k kulla 3 seater sofa", ["SF001"]),
    ("beige 2 seater sofa", ["SF002"]), ("grey sofa", ["SF001"]),
    ("wooden sofa", ["SF004"]), ("velvet sofa", ["SF005"]),
    ("navy blue sofa bed", ["SF006"]), ("sectional sofa", ["SF003"]),
    ("brown 3 seater sofa", ["SF004"]), ("bed venum", BEDS),
    ("show me beds", BEDS), ("walnut bed", ["BD001"]),
    ("white single bed", ["BD004"]), ("grey bed", ["BD003"]),
    ("beige bed", ["BD005"]), ("king bed", ["BD002"]),
    ("storage bed", ["BD003"]), ("chair venum", CHAIRS),
    ("show me chairs", CHAIRS), ("black office chair", ["CH001"]),
    ("white dining chair", ["CH003"]), ("blue study chair", ["CH005"]),
    ("wooden rocking chair", ["CH004"]), ("mustard chair", ["CH002"]),
    ("dining table", TABLES), ("4 seater dining table", ["DT001", "DT003"]),
    ("6 seater dining table", ["DT002", "DT004"]),
    ("white dining table", ["DT003"]), ("wardrobe venum", WARDROBES),
    ("white wardrobe", ["WR001"]), ("grey wardrobe", ["WR003"]),
    ("walnut wardrobe", ["WR002"]), ("wooden wardrobe", ["WR004"]),
    ("study table", DESKS), ("study desk", DESKS),
    ("white study table", ["ST004"]), ("black study table", ["ST003"]),
    ("walnut study table", ["ST002"]), ("writing table", ["ST005"]),
    ("something to sit on while working at a computer", ["CH001", "CH005"]),
    ("a wall mounted surface that folds away", ["ST004"]),
    ("a place to hang clothes with a mirror", ["WR003"]),
    ("a convertible seat for overnight guests", ["SF006"]),
    ("a soft rounded upholstered seat", ["SF005", "CH002"]),
    ("a hydraulic base to hide belongings", ["BD003"]),
    ("a small surface for a laptop in a bedroom", ["ST001"]),
    ("a chair that rocks on curved runners", ["CH004"]),
]
