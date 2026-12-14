"""Shared measurements and rules for the Whitechapel street rebuild (street2). Read this first; do not edit it.

Metres, z up, x east, y north, the same plan as the old set. Dorset Street runs west from Commercial Street; Christ Church
closes the view east; Miller's Court opens through an arch on Dorset Street's north side. The street itself (houses, shop
fronts, setts, pavements, lamps, court, puddles) is built by whitechapel2.build_street() from setkit/street.py.
"""
import numpy as np

# ---- plan lines
DORSET = dict(x0=-8.0, x1=61.0, south=76.5, kerb_s=78.0, kerb_n=83.0, north=84.5)         # facades at y south / north, carriageway between the kerbs
COMMERCIAL = dict(y0=30.0, y1=130.0, west=58.0, kerb_w=61.0, kerb_e=72.0, east=76.0)      # facades at x west / east
PAVE = 0.12                                              # height of the pavements at the house fronts (0.095 at the kerb)
NEAR = (20.0, 50.0, 76.0, 112.0)                         # x0, y0, x1, y1 of the stretch built at full detail
ARCH = dict(x=33.8, half=0.55, spring=1.95, rise=0.3, length=8.0)                         # the passage, from y = 84.5 to 92.5
COURT = (31.3, 92.5, 36.4, 100.5)                        # Miller's Court: x0, y0, x1, y1, flagged at z = PAVE
CHURCH = dict(x=77.0, y=84.0, width=13.0)                # portico front, centre line; yard x 76 .. 80, railings at x 76.2, y 66 .. 100


PUDDLES = [(52.6, 78.9, 0.8), (47.2, 79.8, 0.7), (41.5, 81.3, 0.55), (39.0, 79.0, 0.8), (34.6, 82.1, 0.7), (30.9, 79.7, 0.7), (57.6, 79.6, 0.9), (64.0, 80.4, 0.9), (62.2, 61.5, 0.8), (63.6, 69.5, 0.9),
           (62.4, 87.0, 0.9), (65.6, 60.2, 0.7), (69.3, 78.0, 0.9), (71.0, 88.5, 0.8), (66.0, 93.5, 0.8), (25.5, 81.2, 0.8)]      # x, y, radius


def height(x, y):
    """Top of the setts at plan points (arrays): stand wheels and feet on it. Pavements: PAVE, falling 0.025 to the kerb."""
    from setkit import street as st
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    com = st.camber(x - 66.5, 5.5, y, 0.12, (0.72, 3.0), 3)
    dor = st.camber(y - 80.5, 2.5, x, 0.07, (0.7,), 8)
    t = st.sm(x, 58.8, 61.2)
    return dor * (1 - t) + com * t - st.hollows(x, y, PUDDLES)


LAMPS = [(36.9, 83.3), (49.3, 77.7), (25.0, 77.7), (12.0, 83.3), (60.7, 70.6), (60.7, 90.6), (72.3, 62.0), (72.3, 77.6), (72.3, 92.0), (60.7, 54.0), (60.7, 106.0), (72.3, 46.0), (72.3, 110.0)]
CAMERAS = {                                              # location, look-at, lens mm
    "DorsetEast": ((28.2, 80.0, 1.6), (70.0, 83.4, 7.4), 30),        # new: the hero, up the street to the church
    "Dorset": ((56.6, 81.0, 1.65), (30.0, 80.2, 2.9), 28),           # kept: down Dorset Street from the corner
    "Commercial": ((63.6, 55.0, 1.65), (70.5, 86.0, 9.0), 22),       # moved 21 m north: shops, the corner, the church
    "MillersCourt": ((34.7, 78.9, 1.6), (33.85, 90.0, 2.0), 26),    # kept: the arch, with the court beyond it
    "HighStreet": ((70.6, 99.0, 1.7), (59.0, 66.0, 3.6), 28),        # moved: the shop row and the two corner houses, looking south
    "Aerial": ((69.5, 79.2, 10.0), (40.0, 80.9, 6.9), 22),           # tilted up 12 degrees and widened from 26 mm: Dorset Street with London and the Clock Tower over it
}
DETAILS = {
    "CourtIn": ((33.9, 92.75, 1.6), (34.4, 100.0, 1.9), 20), "ShopWindow": ((62.6, 67.6, 1.6), (58.0, 66.6, 1.75), 28), "Setts": ((44.0, 79.6, 0.5), (53.0, 81.2, 0.15), 35),
    "Lamp": ((38.9, 81.5, 1.8), (36.9, 83.3, 3.3), 45), "Corner": ((63.5, 80.0, 1.65), (57.0, 85.5, 3.6), 24), "Doorway": ((37.6, 80.3, 1.6), (38.2, 76.5, 1.8), 24)}

# ---- builders' places (z of the ground there from height(), or PAVE); yaw = the way the thing faces, radians from +x
MARKET = dict(stalls=[(62.5, 58.6, 3.1416), (62.5, 73.6, 3.1416), (62.5, 95.5, 3.1416)], barrows=[(57.0, 78.7, 0.1), (70.9, 84.5, 1.5)])      # in the gutter of Commercial Street, facing the west pavement
VEHICLES = dict(hansom=(69.4, 70.5, 1.5708), cart=(45.5, 82.1, 3.1))
LOOK = """A Jack the Ripper story, film quality: Spitalfields on a wet October night in 1888. Cold river fog, gaslight in small yellow
pools with halos, lit blinds and shop windows doubled in wet granite setts, black soot on yellow brick, a white church
standing over the end of the street like a ghost. Poor, crowded, mended and dirty, never ruined. No people, no body, no
blood. Dark, but every frame can be read. Nothing floats, nothing is a flat card, no two things alike."""
OWNS = {
    "street (whitechapel2.build_street)": "ground, houses, shop fronts, lamps, the arch and court, railings, puddles, dung, bills and street plates.",
    "market": "stalls, barrows, their goods, awnings and naphtha flares.", "vehicles": "a hansom cab and a coster's cart, unharnessed.",
    "dressing": "barrels, crates, sacks, washing lines, shop goods on the pavement, pump, rags, litter.", "church": "Christ Church in full.",
    "skyline": "the sky, the churchyard and houses behind the church, all roofs beyond the built streets, the Clock Tower, St Paul's."}
