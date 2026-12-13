"""Sector 4 / INT-04, refine pass. Opens the approved set, improves it, saves a new file. Rerunnable; changes nothing else.

1. Prints (system Python with Pillow, on Windows for its fonts):      python sector4_refine.py graphics
   writes tex/refine/*.  They are packed into the .blend, so the saved file needs none of them.
2. Build (Blender 5.2, GPU):
   blender -b sector4_int04_textured.blend --python sector4_refine.py -- [--out sector4_refined.blend] [--feeds <samples>]
   --feeds renders the twelve ceiling-camera pictures from the finished set and plays them on every screen (about a minute
   on a 4090). Without it the screens play the pictures already in tex/refine/feeds (or tex/feeds).
"""
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEX = HERE / "tex" / "refine"
CAMS = {"INT04_SW": "CAM 01  INT-04  SW", "INT04_TABLE": "CAM 02  INT-04  TABLE", "INT04_NE": "CAM 03  INT-04  NE",
        "INT04_DOOR": "CAM 04  INT-04  DOOR", "HALL_WEST": "CAM 05  CORRIDOR C  WEST", "HALL_DOOR": "CAM 06  DOOR 04-A",
        "HALL_EAST": "CAM 07  CORRIDOR C  EAST", "CHECKPOINT": "CAM 08  CHECKPOINT", "BREAK": "CAM 09  BREAK ROOM",
        "OBSERVATION": "CAM 10  OBSERVATION", "OFFICE": "CAM 11  OFFICE 0-12", "BOOTH": "CAM 12  SECURITY BOOTH"}


# =====================================================================================================================
# PRINTS
# =====================================================================================================================
def graphics():
    import textwrap
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
    TEX.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(49)
    F = "C:/Windows/Fonts/"
    INK, RED, BLUE = (28, 28, 32), (168, 26, 22), (26, 40, 120)

    def font(n, s):
        for k in (n, "arial.ttf"):
            try:
                return ImageFont.truetype(F + k, s)
            except OSError:
                pass

    B, R, HAND = "arialbd.ttf", "arial.ttf", "Inkfree.ttf"

    def grain(im, a=0.04):
        return Image.blend(im, Image.effect_noise(im.size, 42).convert("RGB"), a)

    def clouds(size, cell, lo=0, hi=255):
        s = (max(2, size[0] // cell), max(2, size[1] // cell))
        n = Image.effect_noise(s, 120).resize(size, Image.BICUBIC)
        return n.point(lambda v: int(lo + (hi - lo) * v / 255))

    def age(im, a=0.35, edge=True):
        """paper that has hung for a while: uneven yellowing, handled edges, a crease"""
        w, h = im.size
        im = Image.composite(ImageChops.multiply(im, Image.new("RGB", im.size, (226, 210, 172))), im, clouds(im.size, 90, 0, int(255 * a)))
        if edge:
            m = Image.new("L", im.size, 150)
            ImageDraw.Draw(m).rectangle([10, 10, w - 10, h - 10], fill=0)
            m = ImageChops.multiply(m.filter(ImageFilter.GaussianBlur(14)), clouds(im.size, 24, 60, 255))
            im = Image.composite(Image.new("RGB", im.size, (128, 112, 84)), im, m)
        d = ImageDraw.Draw(im, "RGBA")
        y = h * rnd.uniform(0.45, 0.55)
        d.line([(0, y), (w, y + rnd.uniform(-5, 5))], fill=(90, 84, 70, 46), width=2)
        d.line([(0, y + 2), (w, y + 3)], fill=(255, 255, 255, 60), width=2)
        return grain(im, 0.03)

    def emblem(size, colour):
        src = Image.open(HERE / "tex" / "emblem.png").convert("RGBA").resize((size, size))
        out = Image.new("RGBA", (size, size), colour + (0,))
        out.putalpha(src.getchannel("A").point(lambda a: 255 if a > 60 else 0).filter(ImageFilter.GaussianBlur(0.6)))
        return out

    def centre(d, t, y, f, fill, w, x=0):
        d.text((x + (w - d.textlength(t, font=f)) / 2, y), t, font=f, fill=fill)

    def ring(im, x, y, r, col=(110, 74, 40)):
        s = Image.new("RGBA", im.size, col + (0,))
        m = Image.new("L", im.size, 0)
        d = ImageDraw.Draw(m)
        d.ellipse([x - r, y - r, x + r, y + r], outline=150, width=7)
        d.ellipse([x - r + 9, y - r + 8, x + r - 9, y + r - 8], outline=60, width=3)
        s.putalpha(ImageChops.multiply(m, clouds(im.size, 30, 40, 255)))
        im.paste(s, (0, 0), s)

    def stamp(im, t, xy, ang, col=RED, size=40):
        f = font(B, size)
        w = int(f.getlength(t)) + 30
        s = Image.new("RGBA", (w, size + 24), (0, 0, 0, 0))
        d = ImageDraw.Draw(s)
        d.rectangle([2, 2, w - 3, size + 21], outline=col + (210,), width=5)
        d.text((15, 7), t, font=f, fill=col + (210,))
        s.putalpha(ImageChops.multiply(s.getchannel("A"), clouds(s.size, 5, 90, 255)))
        s = s.rotate(ang, expand=True, resample=Image.BICUBIC)
        im.paste(s, xy, s)

    def sheet(name, title, body=(), tint=(243, 240, 231), head=True, table=None, hand=(), big=30, art=None, tabs=None, mark=None, colour=INK):
        """A full A4 notice: the page is filled from top to bottom, not one line at the top of a blank sheet."""
        W, H = 744, 1052
        im = Image.new("RGB", (W, H), tint)
        d = ImageDraw.Draw(im)
        y = 40
        if head:
            e = emblem(84, INK)
            im.paste(e, (40, 34), e)
            d.text((142, 40), "SCP FOUNDATION  /  SITE-19", font=font(B, 30), fill=INK)
            d.text((142, 80), "INTERNAL  -  NOT FOR DISTRIBUTION", font=font(R, 20), fill=(90, 90, 90))
            d.line([(40, 130), (W - 40, 130)], fill=INK, width=5)
            y = 152
        s = 74
        while font(B, s).getlength(title) > W - 90:
            s -= 2
        d.text((44, y), title, font=font(B, s), fill=colour)
        y += s + 26
        if art:
            y = art(im, d, y) + 18
        f = font(R, big)
        for para in body:
            for ln in textwrap.wrap(para, int((W - 88) / (big * 0.49))):
                d.text((44, y), ln, font=f, fill=INK)
                y += int(big * 1.3)
            y += int(big * 0.55)
        if table:
            n, cw, rh = len(table[0]), (W - 88) / len(table[0]), min(58, (H - y - 110) / len(table))
            for r, row in enumerate(table):
                for k, v in enumerate(row):
                    x = 44 + k * cw
                    d.rectangle([x, y, x + cw, y + rh], outline=(60, 60, 60), width=2, fill=(204, 202, 192) if r == 0 else None)
                    d.text((x + 9, y + rh * 0.2), v, font=font(B if r == 0 or k == 0 else R, 25), fill=INK)
                y += rh
            y += 22
        for k, t in enumerate(hand):
            s = Image.new("RGBA", (W, 90), (0, 0, 0, 0))
            ImageDraw.Draw(s).text((20, 10), t, font=font(HAND, 44), fill=(BLUE if k % 2 == 0 else RED) + (235,))
            s = s.rotate(rnd.uniform(-1, 5), expand=True, resample=Image.BICUBIC)
            im.paste(s, (34 + rnd.randint(0, 40), int(min(y, H - 190) - 20)), s)
            y += 62
        if mark:
            stamp(im, *mark)
        if tabs:
            tw = W / 8
            for k in range(8):
                d.line([(k * tw, H - 150), (k * tw, H)], fill=(120, 120, 120), width=2)
                if k in tabs[1]:
                    d.polygon([(k * tw + 1, H), (k * tw + 1, H - 144), (k * tw + tw / 2, H - 150 + rnd.randint(0, 14)), (k * tw + tw - 1, H - 146),
                               (k * tw + tw - 1, H)], fill=(120, 92, 60))
                else:
                    t = Image.new("RGBA", (150, int(tw)), (0, 0, 0, 0))
                    ImageDraw.Draw(t).text((8, tw / 2 - 18), tabs[0], font=font(B, 20), fill=INK)
                    t = t.rotate(90, expand=True)
                    im.paste(t, (int(k * tw), H - 152), t)
        elif head:
            d.text((44, H - 46), f"Form 19-C  rev. {rnd.randint(2, 7)}", font=font(R, 18), fill=(120, 120, 120))
        age(im, rnd.uniform(0.15, 0.5)).save(TEX / f"{name}.jpg", quality=90)

    def bike(im, d, y):
        d.rectangle([44, y, 700, y + 330], fill=(206, 214, 216))
        for cx in (230, 500):
            d.ellipse([cx - 100, y + 110, cx + 100, y + 310], outline=(26, 26, 30), width=9)
            for a in range(0, 180, 20):
                c, s = math.cos(math.radians(a)) * 94, math.sin(math.radians(a)) * 94
                d.line([(cx - c, y + 210 - s), (cx + c, y + 210 + s)], fill=(120, 124, 128), width=1)
        for a, b in (((230, 210), (300, 90)), ((300, 90), (460, 84)), ((300, 90), (350, 214)), ((350, 214), (460, 84)), ((230, 210), (350, 214)),
                     ((500, 210), (454, 56))):
            d.line([(a[0], y + a[1]), (b[0], y + b[1])], fill=(150, 26, 24), width=11)
        d.line([(270, y + 66), (330, y + 66)], fill=(20, 20, 20), width=14)
        d.line([(440, y + 52), (500, y + 44)], fill=(20, 20, 20), width=10)
        return y + 340

    def microwave(im, d, y):
        d.rounded_rectangle([110, y, 634, y + 300], 18, fill=(60, 60, 66))
        d.rounded_rectangle([140, y + 30, 480, y + 270], 10, fill=(20, 20, 22))
        for k in range(26):
            a, r = rnd.uniform(0, 6.3), rnd.uniform(10, 110)
            x, yy, q = 310 + math.cos(a) * r, y + 150 + math.sin(a) * r * .8, rnd.uniform(4, 18)
            d.ellipse([x - q, yy - q, x + q, yy + q], fill=(206, 90, 24))
        d.rectangle([510, y + 40, 604, y + 80], fill=(20, 70, 40))
        for k in range(9):
            d.rectangle([512 + k % 3 * 32, y + 104 + k // 3 * 40, 536 + k % 3 * 32, y + 134 + k // 3 * 40], fill=(190, 190, 186))
        d.line([(90, y - 8), (654, y + 310)], fill=RED, width=16)
        return y + 320

    def hands(im, d, y):
        g = (20, 92, 70)
        for k, t in enumerate(("WET", "SOAP", "SCRUB 20s", "RINSE", "DRY", "GLOVE")):
            x, yy = 50 + k % 3 * 220, y + k // 3 * 190
            d.rounded_rectangle([x, yy, x + 200, yy + 170], 16, outline=g, width=6, fill=(232, 244, 236))
            d.rounded_rectangle([x + 50, yy + 50, x + 120, yy + 104], 18, fill=(222, 178, 148))
            for q in range(4):
                d.rounded_rectangle([x + 112, yy + 46 + q * 15, x + 162, yy + 58 + q * 15], 6, fill=(222, 178, 148), outline=(150, 104, 80))
            d.text((x + 12, yy + 10), str(k + 1), font=font(B, 30), fill=g)
            centre(d, t, yy + 128, font(B, 26), g, 200, x)
        return y + 390

    def plan(im, d, y):
        d.rectangle([60, y, 684, y + 330], fill=(250, 250, 246), outline=INK, width=4)
        for a in ((90, 60, 260, 170, "CAR PARK B"), (290, 60, 470, 170, "SITE-19"), (500, 60, 650, 170, "CAR PARK D"), (90, 220, 650, 290, "ACCESS ROAD")):
            f_ = {"CAR PARK B": (240, 200, 190), "CAR PARK D": (214, 232, 210)}.get(a[4], (226, 226, 222))
            d.rectangle([a[0], y + a[1], a[2], y + a[3]], outline=INK, width=3, fill=f_)
            centre(d, a[4], y + (a[1] + a[3]) / 2 - 12, font(B, 22), INK, a[2] - a[0], a[0])
        d.line([(94, y + 64), (256, y + 166)], fill=RED, width=9)
        d.line([(256, y + 64), (94, y + 166)], fill=RED, width=9)
        return y + 350

    def floorplan(im, d, y):
        green = (20, 140, 70)
        for a in ((60, 250, 684, 330, "CORRIDOR C"), (210, 120, 330, 250, "INT-04"), (210, 20, 330, 120, "OBS-04"), (60, 120, 200, 250, "INT-05"),
                  (340, 170, 430, 250, "BOOTH"), (520, 140, 660, 250, "0-12"), (430, 330, 600, 460, "BREAK"), (60, 340, 170, 450, "STAIR B")):
            d.rectangle([a[0], y + a[1], a[2], y + a[3]], outline=INK, width=5, fill=(232, 236, 230))
            d.text((a[0] + 8, y + a[1] + 8), a[4], font=font(B, 19), fill=INK)
        d.line([(560, y + 290), (120, y + 290), (120, y + 400)], fill=green, width=12)
        d.polygon([(98, y + 396), (142, y + 396), (120, y + 432)], fill=green)
        d.ellipse([228, y + 60, 254, y + 86], fill=RED)
        d.text((260, y + 62), "YOU", font=font(B, 19), fill=RED)
        return y + 480

    names = ["Okafor", "Lindqvist", "Reyes", "Tanaka", "Novak", "Bell", "Mercer", "Ashby"]
    cream, yellow = (248, 240, 206), (250, 226, 130)
    sheet("notice_menu", "CANTEEN - THIS WEEK", ["Hot food 12:00 to 14:00 and 18:30 to 20:00. Night shift: ask for a covered plate."], cream,
          table=[["", "MAIN", "VEG"], ["MON", "Chicken stew", "Lentil dal"], ["TUE", "Beef chilli", "Bean chilli"], ["WED", "Baked cod", "Veg lasagne"],
                 ["THU", "Roast pork", "Stuffed pepper"], ["FRI", "Fish & chips", "Halloumi wrap"], ["SAT", "Leftovers", "Leftovers"]],
          hand=["not the cod. trust me", "seconded - R."])
    sheet("notice_roster", "SHIFT ROSTER - CORRIDOR C", ["Checkpoint C and Observation 04-05. Swaps go through the duty sergeant."],
          table=[["", "06-14", "14-22", "22-06"]] + [[x, *rnd.sample(names, 3)] for x in ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")],
          hand=["Bell / Novak swap Thurs"])
    sheet("notice_lostid", "FOUND: ID CARD", ["A Level 2 card was found in Stairwell B on Tuesday night.", "Collect it from Security with a second form of identification.",
          "Unclaimed cards are cancelled after 48 hours and the holder is interviewed."], yellow, big=38, hand=["third one this month"],
          mark=("CLAIMED", (300, 790), 12, (24, 96, 50), 70))
    sheet("notice_safety", "SAFETY REMINDER", ["1.  Do not prop open the blast doors at Checkpoint C. The airlock interlock is there for a reason.",
          "2.  Never touch SCP-049 or allow it to touch you. Report any contact at once on the red phone.",
          "3.  Lavender is to be signed out from Dr. Smith's office only.", "4.  Two people at all times beyond the yellow line.",
          "5.  If the beacon is red you are already late. Walk, do not run, to Stairwell B."], big=33, mark=("READ THIS", (430, 900), -8, RED, 46))
    sheet("notice_forsale", "FOR SALE", ["Road bicycle, 56 cm frame, new tyres. Barely used because I am always here.", "Ask for Reyes at the checkpoint, day shift."],
          (212, 230, 238), head=False, art=bike, big=36, tabs=("REYES x4417", (1, 2, 5)), hand=["120 o.n.o."])
    sheet("notice_reminder", "MICROWAVE", ["Your lunch. Your mess. Clean it.", "Fish is not to be reheated. This is the final warning.", "- Facilities"],
          (244, 206, 200), head=False, art=microwave, big=42, hand=["it was one time", "it was four times"])
    sheet("notice_drill", "BREACH DRILL - THURSDAY", ["A full containment breach drill will run on Thursday at 10:00.",
          "Corridor C staff muster at Stairwell B. Medical Wing staff shelter in place.", "This is a drill. The beacons and strobes will be live."], yellow, big=34,
          table=[["TIME", "ACTION"], ["10:00", "Alarm, doors seal"], ["10:04", "Muster count"], ["10:15", "Sweep teams in"], ["10:40", "All clear"]],
          mark=("POSTPONED", (330, 850), 10, RED, 56))
    sheet("notice_memo", "MEMO: INTERVIEW SCHEDULE", ["Interrogation 04 is reserved for the SCP-049 origins interview.",
          "Observation 04-05 will be staffed throughout. Dr. Smith is to be briefed afterwards."], big=33,
          table=[["SESSION", "ROOM", "LEAD"], ["1", "INT-04", "Dr. Smith"], ["2", "INT-04", "Dr. Smith"], ["3", "INT-05", "T.B.C."], ["4", "INT-04", "Ethics"]],
          hand=["move 3 to Monday?"])
    sheet("notice_hygiene", "HAND HYGIENE", ["Sanitise on entering and leaving the Medical Wing. PPE is mandatory beyond the red line."], (222, 238, 226), art=hands, big=36,
          colour=(20, 92, 70))
    sheet("notice_parking", "CAR PARK B CLOSED", ["Resurfacing from the 14th to the 21st. Use Car Park D and the shuttle. Vehicles left in B will be moved without notice."],
          cream, art=plan, big=34)
    sheet("notice_social", "QUIZ NIGHT", ["Friday, 19:00, staff canteen. Teams of four.", "No anomalous assistance. Prizes are modest."], (228, 214, 240), head=False, big=46,
          table=[["TEAM", "NAMES"], ["Euclid's Elements", "Bell, Novak, Ives"], ["The Keters", "Reyes + 3"], ["Safe Bet", "Canteen staff"], ["", ""], ["", ""]],
          hand=["sign up here", "049 is NOT allowed"])
    sheet("calllist", "INTERNAL NUMBERS", [], table=[["EXT", "DESK"], ["4401", "Checkpoint C"], ["4404", "Observation 04"], ["4405", "Observation 05"],
          ["4412", "Dr. Smith"], ["4417", "Security booth"], ["4420", "Medical Wing"], ["4433", "Facilities"], ["4450", "Site Director"], ["4499", "BREACH LINE"]],
          hand=["4450 - never before 9"])
    sheet("protocol", "SCP-049  -  ROOM PROTOCOL", ["1.  Restraint bar checked by two staff before entry.",
          "2.  Subject enters cuffed. Hands are freed only when the door is sealed.", "3.  Interviewer keeps 1.2 m. No skin contact.",
          "4.  Glass stays mirrored. Lights in Observation stay low.", "5.  If the subject says the word 'pestilence' about a person in the room, end the session.",
          "6.  Recorder runs from door-open to door-closed."], big=33, mark=("LEVEL 3", (500, 930), 9, RED, 48))
    sheet("logsheet", "OBSERVATION LOG  04", [], table=[["TIME", "EVENT", "INIT"], ["19:02", "Subject seated", "AB"], ["19:06", "Wants lavender", "AB"],
          ["19:14", "Session start", "KO"], ["19:21", "Silent 4 min", "KO"], ["19:38", "Hums a tune", "AB"], ["19:52", "Who is there?", "AB"], ["20:10", "Paused", "KO"]],
          hand=["he looked right at me"], mark=("COPY", (560, 60), 6, RED, 34))
    sheet("evac", "EMERGENCY EVACUATION", ["Corridor C to Stairwell B. Do not use the lifts."], art=floorplan, big=34, colour=(20, 92, 50))

    # ---- note pads
    for k, (t, c) in enumerate((("call\nMercer\n4450", yellow), ("cam 04\nflickers -\nticket in", yellow), ("DO NOT\ntouch\nfader 3", (240, 150, 170)),
                                ("pw is NOT\non this\nnote", (160, 214, 120)), ("coffee\nmoney\n2.40", yellow), ("049 08:00\nbring\nlavender", (140, 200, 230)))):
        im = Image.new("RGB", (300, 300), c)
        d = ImageDraw.Draw(im, "RGBA")
        d.rectangle([0, 0, 300, 44], fill=(0, 0, 0, 14))
        d.multiline_text((22, 50), t, font=font(HAND, 58), fill=(BLUE if k % 3 else INK) + (240,), spacing=4)
        grain(im, 0.03).save(TEX / f"sticky_{k}.jpg", quality=90)

    # ---- white boards
    def board(name, size, draw):
        im = Image.new("RGB", size, (232, 234, 232))
        im = Image.composite(Image.new("RGB", size, (206, 212, 216)), im, clouds(size, 60, 0, 130))       # wiped, never clean
        draw(ImageDraw.Draw(im))
        grain(im.filter(ImageFilter.GaussianBlur(0.7)), 0.015).save(TEX / f"{name}.jpg", quality=91)

    def roster(d):
        d.text((30, 16), "ON POST", font=font(HAND, 74), fill=INK)
        for k in range(9):
            y = 120 + k * 92
            d.line([(20, y), (1004, y)], fill=(120, 124, 128), width=3)
            if k < 8:
                d.text((34, y + 20), ["CKPT C", "BOOTH", "OBS 04", "OBS 05", "INT-04", "MED WING", "STAIR B", "RELIEF"][k], font=font(B, 44), fill=INK)
                d.text((340, y + 8), rnd.choice(names), font=font(HAND, 62), fill=BLUE)
                d.text((690, y + 8), ("06-14", "14-22", "22-06")[k % 3], font=font(HAND, 62), fill=RED if k == 4 else INK)
        d.line([(310, 120), (310, 856)], fill=(120, 124, 128), width=3)
    board("board_roster", (1024, 880), roster)

    def opsboard(d):
        d.text((30, 20), "SESSION 1  -  049  ORIGINS", font=font(HAND, 70), fill=INK)
        for k, t in enumerate(("who built the first mask?", "Venice, 1880 - ask about 035", "lavender = calm? (yes x3)", "DO NOT say 'cure' first")):
            d.text((50, 140 + k * 84), "- " + t, font=font(HAND, 58), fill=(BLUE, INK, BLUE, RED)[k])
        d.ellipse([26, 380, 790, 496], outline=RED, width=6)
        for a, b, t in ((860, 560, "049"), (560, 700, "035"), (1120, 720, "?")):
            d.ellipse([a - 70, b - 60, a + 70, b + 60], outline=INK, width=6)
            centre(d, t, b - 36, font(HAND, 56), INK, 140, a - 70)
        d.line([(800, 596), (624, 664)], fill=INK, width=6)
        d.line([(916, 602), (1062, 680)], fill=INK, width=6)
        d.text((40, 820), "20:10 paused", font=font(HAND, 50), fill=INK)
    board("board_ops", (1280, 960), opsboard)

    # ---- book and binder spines: 20 x 12 cells, no title twice
    subj = ("PATHOLOGY EPIDEMIOLOGY TOXICOLOGY HISTOLOGY NEUROLOGY PHARMACOLOGY OSTEOLOGY IMMUNOLOGY MICROBIOLOGY DERMATOLOGY PSYCHIATRY HAEMATOLOGY "
            "THANATOLOGY PARASITOLOGY ANAESTHESIA RADIOLOGY VIROLOGY SEROLOGY CYTOLOGY EMBRYOLOGY MYCOLOGY OPHTHALMOLOGY").split()
    titles = [p.format(s.title() if k % 2 else s) for k, (p, s) in enumerate((p, s) for p in ("PRINCIPLES OF {}", "{}", "{}  II", "ATLAS OF {}", "LECTURES ON {}") for s in subj)]
    rnd.shuffle(titles)
    titles = ["Venice: A History", "London 1888", "The Black Death 1347-1351", "Medieval Plague Records", "BOTANY: LAVANDULA", "CASE LAW & CUSTODY", "Medical Latin",
              "A French Grammar", "CONTAINMENT ETHICS", "Interview Method", "FORENSIC ANATOMY", "Surgical Technique", "Cranial Nerves", "TRAUMA CARE", "ANOMALOUS BIOLOGY",
              "History of Quarantine", "Masks of the Lagoon", "PROTOCOLS  VOL. III", "FIELD MEDICINE", "Letters from Marseille", "Humours and Vapours", "On Contagion",
              "The Anatomy Act", "ABNORMAL PSYCHOLOGY", "Public Health", "The Barber-Surgeons", "Danse Macabre", "STATISTICS", "Witness Memory", "THE LYING PATIENT"] + titles
    auth = "Hale Okafor Lindqvist Reyes Tanaka Novak Bell Mercer Ives Dumont Kerr Ashby Rossi Vane Pryce Amsel".split()
    cloth = [(92, 26, 22), (24, 38, 70), (28, 60, 42), (98, 74, 42), (38, 38, 40), (126, 116, 98), (66, 38, 70), (38, 70, 80), (120, 62, 34), (60, 26, 32), (150, 138, 112),
             (74, 82, 64), (44, 52, 62), (112, 92, 70), (136, 128, 118), (84, 52, 34)]
    CW, CH = 128, 512
    at = Image.new("RGB", (CW * 20, CH * 12))
    for n in range(240):
        if n < 140:
            c, fade = rnd.choice(cloth), rnd.uniform(0, 0.35)                   # spines bleach towards the light
            c = tuple(int(v * (1 - fade) + 130 * fade) for v in c)
            im = Image.new("RGB", (CW, CH), c)
            d = ImageDraw.Draw(im)
            ink = rnd.choice([(196, 164, 92), (214, 206, 184), (24, 22, 22) if sum(c) > 330 else (188, 152, 84)])
            kind, ty = rnd.randrange(5), 70
            if kind == 0:
                for yy in (44, 52, 410):
                    d.line([(0, yy), (CW, yy)], fill=ink, width=3)
            elif kind == 1:                                                     # raised bands
                for yy in (70, 170, 360, 450):
                    d.rectangle([0, yy, CW, yy + 9], fill=tuple(int(v * 1.25) for v in c))
                    d.rectangle([0, yy + 9, CW, yy + 13], fill=tuple(int(v * 0.55) for v in c))
                ty = 182
            elif kind == 2:                                                     # leather title label
                d.rectangle([8, 60, CW - 8, 330], fill=(70, 20, 18) if c[0] < 100 else (26, 26, 30), outline=ink, width=3)
                ink = (206, 172, 98)
            elif kind == 3:                                                     # paper jacket, two colours
                d.rectangle([0, 0, CW, 130], fill=rnd.choice(cloth))
                ty = 140
            room = {1: 172, 2: 250, 3: 270}.get(kind, 320)
            t, fn, s = titles[n], rnd.choice([B, "timesbd.ttf", "georgia.ttf", "pala.ttf", "GARA.TTF", "ARIALN.TTF"]), 58
            while font(fn, s).getlength(t) > room:
                s -= 1
            strip = Image.new("RGBA", (room + 8, CW), (0, 0, 0, 0))
            ImageDraw.Draw(strip).text(((room - font(fn, s).getlength(t)) / 2, CW / 2 - s * 0.62), t, font=font(fn, s), fill=ink + (235,))
            strip = strip.rotate(-90, expand=True)
            im.paste(strip, (0, ty), strip)
            a = rnd.choice(auth)
            if kind != 1:
                centre(d, a, 424 if kind != 2 else 372, font(R, 22), ink, CW)
            if rnd.random() < 0.35:                                             # library label
                d.rectangle([22, 456, CW - 22, 504], fill=(214, 206, 182))
                centre(d, f"{rnd.randint(570, 619)}.{rnd.randint(1, 99)}", 458, font(R, 20), INK, CW)
                centre(d, a[:3].upper(), 480, font(R, 18), INK, CW)
            rub, dark = 170, 90
        else:
            lab = ["049 INTERVIEWS", "INCIDENT REPORTS", "CONTAINMENT PROC.", "MEDICAL LOGS", "PERSONNEL", "SITE-19 AUDIT", "PHARMACY ORDERS", "ETHICS COMMITTEE",
                   "TRANSFER FORMS", "LAB RESULTS"][n % 10]
            im = Image.new("RGB", (CW, CH), [(206, 204, 194), (28, 28, 32), (30, 50, 98), (124, 34, 30), (60, 66, 62), (96, 92, 84)][(n * 7 + n // 10) % 6])
            d = ImageDraw.Draw(im)
            d.rectangle([18, 40, CW - 18, 330], fill=(232, 226, 206), outline=(50, 50, 50), width=2)
            s = 34
            while font(B, s).getlength(lab) > 270:
                s -= 1
            strip = Image.new("RGBA", (280, CW - 40), (0, 0, 0, 0))
            q = ImageDraw.Draw(strip)
            q.text((8, 6), lab, font=font(B, s), fill=INK)
            q.text((8, 44), f"20{rnd.randint(12, 26)}  {rnd.choice(['A-F', 'G-M', 'N-Z', 'Q1', 'Q2', 'Q3', 'Q4', 'vol. 2', 'vol. 5'])}", font=font(HAND, 34), fill=BLUE)
            strip = strip.rotate(-90, expand=True)
            im.paste(strip, (20, 44), strip)
            d.ellipse([40, 388, 88, 436], fill=(150, 150, 150))
            d.ellipse([46, 394, 82, 430], fill=(10, 10, 10))
            rub, dark = 130, 60
        m = Image.new("L", (CW, CH), 0)                                         # rubbed head, tail and joints
        q = ImageDraw.Draw(m)
        for r_ in ([0, 0, CW, 12], [0, CH - 12, CW, CH], [0, 0, 5, CH], [CW - 5, 0, CW, CH]):
            q.rectangle(r_, fill=rub)
        m = ImageChops.multiply(m.filter(ImageFilter.GaussianBlur(4)), clouds((CW, CH), 7, 0, 255))
        im = Image.composite(Image.new("RGB", im.size, (178, 160, 128)), im, m)
        im = Image.composite(Image.new("RGB", im.size, (30, 24, 18)), im, clouds(im.size, 40, 0, dark))
        q = ImageDraw.Draw(im, "RGBA")
        for _ in range(rnd.randint(0, 3)):
            xx = rnd.randint(30, 98)
            q.line([(xx, rnd.randint(0, 90)), (xx + rnd.randint(-3, 3), rnd.randint(300, 512))], fill=(200, 186, 160, 60), width=2)
        at.paste(grain(im, 0.05), (n % 20 * CW, n // 20 * CH))
    at.save(TEX / "spines2.jpg", quality=90)

    # ---- snack bags: twelve brands
    brands = [("CRISPO", "SEA SALT", (196, 30, 26), (250, 208, 40)), ("Zapps", "CHEESE PUFFS", (238, 126, 16), (255, 236, 150)),
              ("NOOK", "SALTED PRETZELS", (26, 74, 152), (232, 232, 224)), ("MAIZ", "CORN CHIPS", (240, 190, 24), (170, 30, 20)),
              ("Popp'd", "BUTTER POPCORN", (224, 222, 210), (190, 26, 30)), ("GREEN HILL", "SOUR CREAM", (34, 116, 58), (236, 240, 220)),
              ("KETTLE&CO", "BLACK PEPPER", (34, 32, 36), (206, 168, 92)), ("Trail 9", "NUTS & RAISINS", (112, 66, 34), (240, 214, 150)),
              ("WAVEZ", "PAPRIKA", (150, 24, 84), (255, 200, 60)), ("BISCO", "CHOC CHIP", (78, 160, 196), (255, 250, 236)),
              ("HALO", "RICE CAKES", (206, 210, 216), (60, 80, 130)), ("Choco Bar", "CARAMEL", (72, 30, 22), (236, 176, 60))]
    at = Image.new("RGB", (320 * 4, 440 * 3))
    for n, (br, fl, c, a) in enumerate(brands):
        im = Image.new("RGB", (320, 440), c)
        d = ImageDraw.Draw(im)
        d.polygon([(0, 270), (320, 190), (320, 440), (0, 440)], fill=tuple(int(v * 0.6) for v in c))
        d.ellipse([-60, 30, 380, 190], fill=a)
        s = 76
        while font("ariblk.ttf", s).getlength(br) > 270:
            s -= 2
        centre(d, br, 108 - s * 0.7, font("ariblk.ttf", s), c if sum(c) < 560 else (40, 40, 60), 320)
        for _ in range(26):                                                      # a heap of what is inside
            x, y, r, k = rnd.gauss(170, 62), rnd.gauss(312, 34), rnd.uniform(18, 34), rnd.uniform(0.75, 1.1)
            base = {2: (150, 84, 34), 7: (136, 80, 42), 9: (176, 118, 62), 11: (84, 44, 24), 4: (246, 232, 180), 10: (238, 226, 196)}.get(n, (236, 178, 72))
            col = tuple(int(min(255, v * k)) for v in base)
            d.ellipse([x - r, y - r * 0.7, x + r, y + r * 0.7], fill=col, outline=tuple(int(v * 0.6) for v in col), width=2)
            d.arc([x - r * 0.7, y - r * 0.5, x + r * 0.5, y + r * 0.4], 190, 300, fill=tuple(min(255, int(v * 1.25)) for v in col), width=3)
        centre(d, fl, 204, font(B, 25), a if sum(a) > 380 else (255, 255, 255), 320)
        d.text((14, 408), "45 g", font=font(B, 20), fill=(255, 255, 255))
        at.paste(grain(im.filter(ImageFilter.GaussianBlur(0.6)), 0.02), (n % 4 * 320, n // 4 * 440))
    at.save(TEX / "snacks.jpg", quality=91)

    # ---- drink buttons: a can and a name on each
    for n, (nm, col) in enumerate((("COLA", (176, 18, 20)), ("SODA", (20, 70, 170)), ("LIME", (50, 140, 44)), ("ORANGE", (224, 104, 14)), ("GRAPE", (92, 34, 130)), ("TONIC", (206, 170, 40)))):
        im = Image.new("RGB", (256, 232), (236, 238, 236))
        d = ImageDraw.Draw(im)
        for q in range(72):                                                     # shaded cylinder
            s = 0.45 + 0.75 * math.sin(math.pi * (q + 8) / 88)
            d.line([(22 + q, 34), (22 + q, 196)], fill=tuple(int(min(255, v * s)) for v in col))
        d.ellipse([26, 22, 90, 44], fill=(176, 178, 180), outline=(120, 120, 124), width=3)
        d.ellipse([26, 188, 90, 206], fill=(150, 152, 154))
        d.ellipse([34, 84, 82, 132], fill=(240, 240, 236))
        s = 56
        while font("ariblk.ttf", s).getlength(nm) > 136:
            s -= 2
        d.text((108, 70), nm, font=font("ariblk.ttf", s), fill=col)
        d.text((110, 142), "33 cl  1.00", font=font(B, 25), fill=INK)
        grain(im.filter(ImageFilter.GaussianBlur(0.6)), 0.03).save(TEX / f"drink_{n}.jpg", quality=91)

    # ---- camera overlays
    for k, (n, lab, W_) in enumerate((n, lab, w_) for w_ in (960, 580) for n, lab in CAMS.items()):      # 16:9 monitors, 5:4 wall
        im = Image.new("RGBA", (W_, 540), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        f, w = font("consolab.ttf", 34 if W_ > 600 else 31), (232, 238, 236, 235)

        def put(x, y, t, right=False):
            x = x - d.textlength(t, font=f) if right else x
            d.text((x + 2, y + 2), t, font=f, fill=(0, 0, 0, 200))
            d.text((x, y), t, font=f, fill=w)
        put(30, 22, lab)
        y_ = 22 if W_ > 600 else 64
        d.ellipse([W_ - 126, y_ + 8, W_ - 104, y_ + 30], fill=(226, 34, 28, 255))
        put(W_ - 30, y_, "REC", True)
        put(30, 482, "2026-11-13  20:14:%02d" % (7 + k % 2))
        if W_ > 600:
            put(930, 482, "25 FPS", True)
        for x, y, sx, sy in ((14, 14, 1, 1), (W_ - 14, 14, -1, 1), (14, 526, 1, -1), (W_ - 14, 526, -1, -1)):
            d.line([(x, y), (x + 34 * sx, y)], fill=w, width=2)
            d.line([(x, y), (x, y + 24 * sy)], fill=w, width=2)
        im.save(TEX / f"hud_{n}{'' if W_ > 600 else '_sq'}.png")

    # ---- terminals
    def term(name, lines, col, bg, title):
        im = Image.new("RGB", (1024, 768), bg)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 1024, 46], fill=col)
        d.text((16, 8), title, font=font("consolab.ttf", 28), fill=bg)
        for k, t in enumerate(lines):
            d.text((28, 70 + k * 40), t, font=font("consola.ttf", 31), fill=col if not t.startswith("!") else (230, 80, 50))
        im.save(TEX / f"{name}.jpg", quality=90)
    term("term_ops", ["ROOM      TEMP   O2     DOOR     STATE", "INT-04    18.4   20.9   OPEN     ATTENDED", "INT-05    17.9   20.9   SEALED   EMPTY",
                      "OBS-04    21.2   20.8   SHUT     ATTENDED", "CKPT-C    19.0   20.9   CYCLE    NORMAL", "MED-W     20.5   21.0   SEALED   LOCKED", "",
                      "! 19:52  INT-04  AUDIO PEAK  -3 dB", "  19:38  INT-04  TONE 440 Hz  UNIDENTIFIED", "  19:06  INT-04  REQUEST LOGGED", "", "> _"],
         (96, 214, 150), (6, 12, 10), " ENVMON 3.2                         NODE 04")
    term("term_smith", ["FILE    049-O-1        REV  C", "AUTHOR  SMITH", "", "The subject is courteous and tired. He asks", "after the lavender before he asks after the",
                        "date. When I do not answer he describes the", "room behind the glass, correctly, including", "the number of people in it.", "",
                        "I have moved the observers.", "", "Recommend: _"], (206, 196, 160), (18, 20, 34), " NOTES                                 UNSAVED")

    # ---- Dr. Smith's desk photograph: two people at the sea, evening, taken against the light
    W, H = 900, 640
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    for y in range(H):
        (a0, b0, t) = ((92, 112, 150), (244, 178, 112), y / 360) if y < 360 else ((150, 120, 108), (64, 56, 60), (y - 360) / 280)
        d.line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(a0, b0)))
    sun = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sun).ellipse([580, 250, 660, 330], fill=255)
    im = Image.composite(Image.new("RGB", (W, H), (255, 226, 170)), im, sun.filter(ImageFilter.GaussianBlur(44)))
    im = Image.composite(Image.new("RGB", (W, H), (255, 244, 214)), im, sun.filter(ImageFilter.GaussianBlur(5)))
    d = ImageDraw.Draw(im)
    for _ in range(260):
        y = rnd.uniform(362, 480)
        x = rnd.gauss(610, 24 + (y - 360) * 0.6)
        d.line([(x, y), (x + rnd.uniform(6, 40), y)], fill=(255, 210, 150), width=2)
    d.polygon([(0, 500), (W, 470), (W, H), (0, H)], fill=(58, 48, 46))
    fig = Image.new("L", (W, H), 0)
    q = ImageDraw.Draw(fig)
    for x, s, lean in ((330, 1.0, 1), (438, 0.9, -1)):
        g = 576
        q.ellipse([x - 25 * s + lean * 6, g - 332 * s, x + 25 * s + lean * 6, g - 268 * s], fill=255)
        q.polygon([(x - 14, g - 284 * s), (x + 14, g - 284 * s), (x + 50 * s, g - 246 * s), (x + 40 * s, g - 120 * s), (x - 40 * s, g - 120 * s), (x - 50 * s, g - 246 * s)], fill=255)
        q.polygon([(x - 38 * s, g - 130 * s), (x + 38 * s, g - 130 * s), (x + 32 * s, g), (x + 8, g), (x, g - 90 * s), (x - 8, g), (x - 32 * s, g)], fill=255)
    q.polygon([(424, 276), (500, 262), (512, 280), (462, 316)], fill=255)          # her hair in the wind
    q.line([(366, 340), (412, 366), (452, 344)], fill=255, width=22)               # an arm round a shoulder
    q.polygon([(404, 440), (474, 440), (494, 520), (392, 520)], fill=255)          # her skirt
    fig = fig.filter(ImageFilter.GaussianBlur(3)).point(lambda v: max(0, min(255, (v - 90) * 4)))
    rim = ImageChops.subtract(ImageChops.offset(fig, 4, 0), fig)
    im = Image.composite(Image.new("RGB", (W, H), (34, 28, 34)), im, fig)
    im = Image.composite(Image.new("RGB", (W, H), (250, 190, 130)), im, rim.filter(ImageFilter.GaussianBlur(1)))
    ImageDraw.Draw(im).text((W - 190, H - 48), "'09  8 23", font=font("consolab.ttf", 30), fill=(255, 150, 60))
    grain(im.filter(ImageFilter.GaussianBlur(0.8)), 0.05).save(TEX / "photo_smith.jpg", quality=92)

    # ---- newspaper, folder for INT-04, recorder face
    im = Image.new("RGB", (900, 900), (214, 208, 192))
    d = ImageDraw.Draw(im)
    centre(d, "The Morning Register", 22, font("OLDENGL.TTF", 84), INK, 900)
    d.line([(24, 130), (876, 130)], fill=INK, width=4)
    centre(d, "POWER CUT BLAMED ON WEATHER", 146, font("timesbd.ttf", 50), INK, 900)
    for c_ in range(4):
        for k in range(38):
            x, y = 28 + c_ * 216, 226 + k * 17
            if not (c_ in (1, 2) and k < 17):
                d.line([(x, y), (x + rnd.choice([196, 196, 196, 150]), y)], fill=(84, 82, 78), width=5)
    d.rectangle([244, 222, 656, 500], fill=(120, 118, 112))
    for k in range(9):
        d.rectangle([250 + k * 45, 500 - rnd.randint(60, 220), 290 + k * 45, 500], fill=rnd.choice([(60, 60, 58), (84, 82, 80), (40, 40, 40)]))
    age(im, 0.4, False).save(TEX / "newspaper.jpg", quality=90)

    im = Image.new("RGB", (1000, 720), (186, 152, 96))
    d = ImageDraw.Draw(im)
    d.rectangle([70, 70, 620, 290], fill=(232, 226, 208), outline=(90, 80, 60), width=3)
    d.text((92, 82), "SCP-049", font=font(B, 88), fill=INK)
    d.text((96, 186), "INTERROGATION 04 / SESSION 1", font=font("courbd.ttf", 27), fill=INK)
    d.text((96, 226), "READ ALOUD BEFORE ENTRY", font=font("courbd.ttf", 27), fill=RED)
    ring(im, 780, 470, 92)
    stamp(im, "CONFIDENTIAL", (180, 420), 10, RED, 74)
    age(im, 0.4).save(TEX / "folder_int04.jpg", quality=90)
    print("PRINTS", len(list(TEX.glob("*.*"))), "in", TEX)


if __name__ == "__main__" and sys.argv[1:2] == ["graphics"]:
    graphics()
    sys.exit()


# =====================================================================================================================
# BUILD (Blender)
# =====================================================================================================================
import bpy  # noqa: E402
import bmesh  # noqa: E402
from mathutils import Matrix, Vector, noise as mnoise  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = HERE / (ARGS[ARGS.index("--out") + 1] if "--out" in ARGS else "sector4_refined.blend")
FEED_SAMPLES = int(ARGS[ARGS.index("--feeds") + 1]) if "--feeds" in ARGS else 0
O, MATS = bpy.data.objects, bpy.data.materials
random.seed(1949)
SC = bpy.context.scene
REF = bpy.data.collections.new("REFINE")
SC.collection.children.link(REF)


def sub(name):
    c = bpy.data.collections.new("REFINE_" + name)
    REF.children.link(c)
    return c


# ---------------------------------------------------------------------------------------------------------------------
# shader helper
# ---------------------------------------------------------------------------------------------------------------------
class G:
    """Node helper. G(mat) adds to a material; G("name") starts a new one with a Principled BSDF."""

    def __init__(self, mat):
        if isinstance(mat, str):
            mat = MATS.new(mat)
            mat.use_nodes = True
        self.mat, self.nt = mat, mat.node_tree
        self.b = next((n for n in self.nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        self._pos = None

    def n(self, kind, **kw):
        x = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in kw.items():
            setattr(x, k, v)
        return x

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        elif isinstance(v, tuple) and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1)
        else:
            sock.default_value = v

    @property
    def pos(self):
        if self._pos is None:
            self._pos = self.n("NewGeometry").outputs["Position"]
        return self._pos

    def obj(self):
        return self.n("TexCoord").outputs["Object"]

    def mp(self, v, scale=(1, 1, 1), loc=(0, 0, 0), rot=(0, 0, 0)):
        m = self.n("Mapping")
        self.put(m.inputs["Vector"], v)
        m.inputs["Scale"].default_value, m.inputs["Location"].default_value, m.inputs["Rotation"].default_value = scale, loc, rot
        return m.outputs["Vector"]

    def noise(self, scale, detail=4.0, rough=0.6, stretch=(1, 1, 1), loc=(0, 0, 0), v=None):
        t = self.n("TexNoise")
        self.put(t.inputs["Vector"], self.mp(v or self.pos, stretch, loc))
        t.inputs["Scale"].default_value, t.inputs["Detail"].default_value, t.inputs["Roughness"].default_value = scale, detail, rough
        return t.outputs[0]

    def voro(self, scale, feature="F1", out="Distance", v=None, rand=1.0):
        t = self.n("TexVoronoi", feature=feature)
        self.put(t.inputs["Vector"], v or self.pos)
        t.inputs["Scale"].default_value = scale
        t.inputs["Randomness"].default_value = rand
        return t.outputs[out]

    def ramp(self, x, lo, hi, a=0.0, b=1.0):
        m = self.n("MapRange", clamp=True, interpolation_type="SMOOTHSTEP")
        self.put(m.inputs["Value"], x)
        for k, v in (("From Min", lo), ("From Max", hi), ("To Min", a), ("To Max", b)):
            m.inputs[k].default_value = v
        return m.outputs["Result"]

    def m(self, op, a, b=0.0):
        x = self.n("Math", operation=op)
        self.put(x.inputs[0], a)
        if len(x.inputs) > 1:
            self.put(x.inputs[1], b)
        return x.outputs[0]

    def mul(self, *xs):
        r = xs[0]
        for x in xs[1:]:
            r = self.m("MULTIPLY", r, x)
        return r

    def mix(self, f, a, b, blend="MIX"):
        x = self.n("Mix", data_type="RGBA", blend_type=blend)
        self.put(x.inputs["Factor"], f)
        self.put(x.inputs[6], a)
        self.put(x.inputs[7], b)
        return x.outputs[2]

    def lerp(self, f, a, b):
        x = self.n("Mix", data_type="FLOAT")
        self.put(x.inputs["Factor"], f)
        self.put(x.inputs[2], a)
        self.put(x.inputs[3], b)
        return x.outputs[0]

    def sep(self, v):
        s = self.n("SeparateXYZ")
        self.put(s.inputs[0], v)
        return s.outputs

    def bump(self, h, strength, dist, base=None):
        b = self.n("Bump")
        b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = strength, dist
        self.put(b.inputs["Height"], h)
        if base is not None:
            self.put(b.inputs["Normal"], base)
        return b.outputs["Normal"]

    def cur(self, name):
        """what feeds a Principled input now: a socket, or its plain value"""
        s = self.b.inputs[name]
        if s.is_linked:
            return s.links[0].from_socket
        v = s.default_value
        return tuple(v)[:3] if name == "Base Color" else v

    def set(self, **kw):
        for k, v in kw.items():
            self.put(self.b.inputs[k.replace("_", " ")], v)
        return self

    def image(self, path, uv=None, colour=True, ext="EXTEND"):
        t = self.n("TexImage", extension=ext)
        t.image = bpy.data.images.load(str(path), check_existing=True)
        if not colour:
            t.image.colorspace_settings.name = "Non-Color"
        if uv:
            self.put(t.inputs["Vector"], uv)
        return t


def plain(name, rgb, rough=0.6, metal=0.0, emit=None, power=1.0, **kw):
    if name in MATS:
        return MATS[name]
    g = G(name)
    g.set(Base_Color=rgb, Roughness=rough, Metallic=metal, **kw)
    if emit:
        g.set(Emission_Color=emit, Emission_Strength=power)
    return g.mat


def dress(name, edge=0.0, bare=(0.3, 0.3, 0.29), dirt=0.5, grime=(0.012, 0.010, 0.008), dust=0.0, scratch=0.0, radius=0.004, metal_edge=0.6, seed=0.0, smudge=0.12):
    """Wear laid over an existing Principled material: rounded, rubbed edges; dirt gathered in corners; dust on top faces;
    fine scratches and hand smudges in the gloss."""
    mat = MATS.get(name)
    if not mat:
        print("NO MATERIAL", name)
        return
    g = G(mat)
    if not g.b:
        return
    col, rough, metal = g.cur("Base Color"), g.cur("Roughness"), g.cur("Metallic")
    s = g.b.inputs["Normal"]
    old = s.links[0].from_socket if s.is_linked else None
    geo = g.n("NewGeometry")
    nrm = old
    if edge:
        bv = g.n("Bevel", samples=4)
        bv.inputs["Radius"].default_value = radius
        if old is not None and old.node.type in ("BUMP",) and not old.node.inputs["Normal"].is_linked:
            g.put(old.node.inputs["Normal"], bv.outputs["Normal"])
        elif old is None:
            nrm = bv.outputs["Normal"]
        dot = g.n("VectorMath", operation="DOT_PRODUCT")
        g.put(dot.inputs[0], bv.outputs["Normal"])
        g.put(dot.inputs[1], geo.outputs["True Normal"])
        e = g.ramp(dot.outputs["Value"], 0.995, 0.86)
        brk = g.ramp(g.noise(34, 6, 0.75, loc=(seed, 0, 0)), 0.42, 0.58)
        e = g.mul(e, brk, edge)
        col = g.mix(e, col, bare)
        rough = g.lerp(e, rough, 0.34)
        metal = g.lerp(e, metal, metal_edge)
    if dirt:
        ao = g.n("AmbientOcclusion", samples=4)
        ao.inputs["Distance"].default_value = 0.09
        d = g.mul(g.ramp(ao.outputs["AO"], 0.78, 0.25), g.ramp(g.noise(11, 6, 0.7, loc=(seed, 4, 0)), 0.3, 0.62), dirt)
        blot = g.mul(g.ramp(g.noise(2.6, 7, 0.7, loc=(2, seed, 5)), 0.56, 0.74), dirt * 0.35)
        d = g.m("MAXIMUM", d, blot)
        col = g.mix(d, col, grime)
        rough = g.lerp(d, rough, 0.82)
        metal = g.lerp(d, metal, 0.1)
    if scratch:
        a = g.noise(1.0, 3, 0.6, stretch=(420, 5, 5), loc=(seed, 0, 0))
        b = g.noise(1.0, 3, 0.6, stretch=(6, 380, 6), loc=(0, seed, 0))
        sc_ = g.mul(g.m("MAXIMUM", g.ramp(a, 0.68, 0.73), g.ramp(b, 0.69, 0.74)), g.ramp(g.noise(3.1, 3, 0.5), 0.42, 0.6), scratch)
        rough = g.lerp(sc_, rough, 0.62)
        col = g.mix(g.mul(sc_, 0.5), col, bare)
    if smudge:
        rough = g.m("ADD", rough, g.ramp(g.noise(7.5, 5, 0.65, loc=(seed, 1, 8)), 0.35, 0.7, -smudge, smudge))
    if dust:
        up = g.ramp(g.sep(geo.outputs["Normal"])[2], 0.75, 0.98)
        q = g.mul(up, g.ramp(g.noise(5.0, 6, 0.7, loc=(8, seed, 1)), 0.35, 0.75), dust)
        col = g.mix(q, col, (0.19, 0.18, 0.165))
        rough = g.lerp(q, rough, 0.95)
    g.set(Base_Color=col, Roughness=rough, Metallic=metal)
    if nrm is not None and nrm is not old:
        g.set(Normal=nrm)


# ---------------------------------------------------------------------------------------------------------------------
# mesh helper
# ---------------------------------------------------------------------------------------------------------------------
def link(name, me, c, mat=None, mw=None, smooth=False):
    if mat:
        for m in mat if isinstance(mat, (list, tuple)) else [mat]:
            me.materials.append(m if not isinstance(m, str) else MATS[m])
    if smooth:
        me.shade_smooth()
    o = O.new(name, me)
    if mw is not None:
        o.matrix_world = mw
    c.objects.link(o)
    return o


def box(name, lo, hi, c, mat, bevel=0.0, mw=None, seg=2):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    lo, hi = Vector(lo), Vector(hi)
    for v in bm.verts:
        v.co = Vector([lo[i] + (v.co[i] + 0.5) * (hi[i] - lo[i]) for i in range(3)])
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=seg, profile=0.7, affect="EDGES", clamp_overlap=True)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = link(name, me, c, mat, mw)
    if bevel:
        me.shade_smooth()
        o.modifiers.new("WN", "WEIGHTED_NORMAL").keep_sharp = True
    return o


def basis(origin, z, x=None):
    """matrix whose +Z is `z` (and +X near `x`)"""
    z = Vector(z).normalized()
    x = Vector(x) if x is not None else (Vector((1, 0, 0)) if abs(z.x) < 0.9 else Vector((0, 1, 0)))
    x = (x - z * x.dot(z)).normalized()
    y = z.cross(x)
    return Matrix.Translation(origin) @ Matrix((x, y, z)).transposed().to_4x4()


def lathe(name, prof, c, mat, mw, n=32, smooth=True):
    """(radius, height) profile turned about local Z"""
    vs, fs = [], []
    for r, h in prof:
        for k in range(n):
            a = 2 * math.pi * k / n
            vs.append((r * math.cos(a), r * math.sin(a), h))
    for i in range(len(prof) - 1):
        for k in range(n):
            j = (k + 1) % n
            fs.append((i * n + k, i * n + j, (i + 1) * n + j, (i + 1) * n + k))
    if prof[0][0] > 1e-5:
        fs.append(tuple(reversed(range(n))))
    if prof[-1][0] > 1e-5:
        fs.append(tuple((len(prof) - 1) * n + k for k in range(n)))
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    o = link(name, me, c, mat, mw)
    if smooth:
        me.shade_smooth()
        o.modifiers.new("ES", "EDGE_SPLIT").split_angle = math.radians(38)
    return o


def tube(name, pts, r, c, mat, res=6, smooth=True, cyclic=False, radii=None, parent=None):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.resolution_u, cu.use_fill_caps = "3D", r, 3, res, True
    sp = cu.splines.new("NURBS" if smooth and len(pts) > 2 else "POLY")
    sp.points.add(len(pts) - 1)
    for k, (p, q) in enumerate(zip(sp.points, pts)):
        p.co = (*q, 1)
        p.radius = radii[k] if radii else 1.0
    if sp.type == "NURBS":
        sp.order_u, sp.use_endpoint_u = min(4, len(pts)), not cyclic
    sp.use_cyclic_u = cyclic
    cu.materials.append(mat if not isinstance(mat, str) else MATS[mat])
    o = O.new(name, cu)
    c.objects.link(o)
    return o


FONT = next((f for f in bpy.data.fonts if "bd" in f.name.lower() or "bold" in f.name.lower()), None) or next((f for f in bpy.data.fonts if f.name != "Bfont"), None)


def text(name, body, size, c, mat, mw, depth=0.0003):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y, cu.extrude = body, size, "CENTER", "CENTER", depth
    if FONT:
        cu.font = FONT
    cu.materials.append(mat if not isinstance(mat, str) else MATS[mat])
    o = O.new(name, cu)
    o.matrix_world = mw
    c.objects.link(o)
    return o


def print_mat(stem, rough=0.75, emit=0.0):
    k = "MAT_print_" + stem
    if k in MATS:
        return MATS[k]
    g = G(k)
    t = g.image(TEX / f"{stem}.jpg")
    g.set(Roughness=rough)
    if emit:
        g.set(Base_Color=(0.01, 0.01, 0.01), Emission_Color=t.outputs["Color"], Emission_Strength=emit, Roughness=0.2)
    else:
        g.set(Base_Color=t.outputs["Color"])
    return g.mat


def paper(name, stem, w, h, mw, c, curl=0.006, seed=0, n=10, thick=0.0):
    """A printed sheet that behaves like paper: pinned or lying at its middle/top, corners lifting along local +Z."""
    rnd = random.Random(seed * 31 + len(stem))
    lift = [rnd.uniform(0.2, 1.0) for _ in range(4)]
    vs, fs, uv = [], [], []
    for j in range(n + 1):
        for i in range(n + 1):
            u, v = i / n, j / n
            corner = (lift[0] * (1 - u) ** 4 * (1 - v) ** 3 + lift[1] * u ** 4 * (1 - v) ** 3 + 0.35 * lift[2] * (1 - u) ** 5 * v ** 5 + 0.35 * lift[3] * u ** 5 * v ** 5)
            vs.append(((u - 0.5) * w, (v - 0.5) * h, 0.0006 + thick + curl * corner + 0.0006 * math.sin(u * 5 + lift[0] * 6) * math.sin(v * 4)))
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            fs.append((a, a + 1, a + n + 2, a + n + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    l_ = me.uv_layers.new(name="UVMap")
    for p in me.polygons:
        for li, vi in zip(p.loop_indices, p.vertices):
            l_.data[li].uv = (vi % (n + 1) / n, vi // (n + 1) / n)
    return link(name, me, c, print_mat(stem), mw, smooth=True)


def drop(pattern):
    k = 0
    for o in [o for o in O if re.match(pattern, o.name)]:
        for ch in o.children_recursive:
            O.remove(ch)
            k += 1
        O.remove(o)
        k += 1
    if not k:
        print("NOTHING TO DROP", pattern)
    return k


def wbb(o):
    P = [o.matrix_world @ Vector(q) for q in o.bound_box]
    return Vector([min(p[i] for p in P) for i in range(3)]), Vector([max(p[i] for p in P) for i in range(3)])


LIT = sub("LIGHTING")


def lamp(kind, name, loc, watts, colour, target=None, size=0.1, cone=60, blend=0.6, seen=False, size_y=None):
    li = bpy.data.lights.new(name, kind)
    li.energy, li.color = watts, colour
    if kind == "AREA":
        li.size = size
        if size_y:
            li.shape, li.size_y = "RECTANGLE", size_y
    else:
        li.shadow_soft_size = size
    if kind == "SPOT":
        li.spot_size, li.spot_blend = math.radians(cone), blend
    o = O.new(name, li)
    o.location = loc
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    LIT.objects.link(o)
    o.visible_camera = False
    if not seen:                                # a fill must never show up as a pale slab in the mirror glass
        o.visible_glossy = o.visible_transmission = False
        o.visible_volume_scatter = False        # only the real lamps draw beams in the haze; this also keeps its noise down
    return o


def power(pattern, watts=None, colour=None, hide=None):
    k = 0
    for o in O:
        if o.type == "LIGHT" and re.match(pattern, o.name):
            if watts is not None:
                o.data.energy = watts
            if colour:
                o.data.color = colour
            if hide:
                o.visible_glossy = o.visible_transmission = False
            k += 1
    if not k:
        print("NO LIGHT", pattern)


# =====================================================================================================================
# 1. SURFACES
# =====================================================================================================================
def surfaces():
    for o in bpy.data.collections["DECALS"].objects:                       # clear film round a stencil must not cast contact dirt
        o.visible_shadow = False
    for o in O:                                                               # the haze boxes stand 2 cm off every wall: the dirt shader took them for corners
        if o.name.startswith("Haze_"):
            o.visible_shadow = False
    # ---- concrete: smooth, cast, streaked. The old pit and grain noises made it look pebbly close up.
    for nm in ("MAT_wall", "MAT_ceiling"):
        g = G(MATS[nm])
        for t in [t for t in g.nt.nodes if t.type == "TEX_NOISE"]:
            sc_ = round(t.inputs["Scale"].default_value)
            for l in [l for o_ in t.outputs for l in o_.links]:
                to = l.to_node
                if sc_ == 38 and to.type == "MAP_RANGE":                    # pin holes: a few, not a rash
                    to.inputs["From Min"].default_value, to.inputs["From Max"].default_value = 0.17, 0.2
                if sc_ == 26 and to.type == "BUMP":
                    to.inputs["Strength"].default_value, to.inputs["Distance"].default_value = 0.1, 0.004
        col, rough = g.cur("Base Color"), g.cur("Roughness")
        geo = g.n("NewGeometry")
        x, y, z = g.sep(g.pos)
        nz = g.m("ABSOLUTE", g.sep(geo.outputs["True Normal"])[2])
        wall = g.ramp(nz, 0.5, 0.2)
        u = g.m("ADD", x, y)
        # formwork: board joints every 1.2 m up and 1.25 m along, faint
        fu, fz = g.m("ABSOLUTE", g.m("SUBTRACT", g.m("FRACT", g.m("DIVIDE", g.m("ADD", u, 40.3), 1.25)), 0.5)), g.m("ABSOLUTE", g.m("SUBTRACT", g.m("FRACT", g.m("DIVIDE", z, 1.2)), 0.5))
        seam = g.m("MAXIMUM", g.ramp(fu, 0.4972, 0.4988), g.ramp(fz, 0.4970, 0.4988))
        seam = g.mul(seam, wall)
        # water: thin runs that start at the joints, pale lime beside dark algae; splash and scuff line near the floor
        run = g.mul(g.ramp(g.noise(1.0, 5, 0.65, stretch=(11, 11, 0.22), loc=(3, 1, 0)), 0.57, 0.7), g.ramp(g.noise(0.8, 3, 0.5, loc=(0, 0, 9)), 0.42, 0.62), wall)
        lime = g.mul(g.ramp(g.noise(1.0, 5, 0.65, stretch=(15, 15, 0.3), loc=(8, 2, 4)), 0.62, 0.72), wall)
        low = g.mul(g.ramp(g.m("ADD", z, g.mul(g.noise(3.0, 5, 0.6), 0.5)), 0.62, 0.22), wall)
        scuff = g.mul(g.ramp(g.noise(1.0, 4, 0.7, stretch=(2.2, 2.2, 34), loc=(5, 5, 5)), 0.63, 0.69), g.ramp(g.m("ABSOLUTE", g.m("SUBTRACT", z, 0.75)), 0.5, 0.1), wall)
        col = g.mix(g.mul(run, 0.5), col, (0.014, 0.015, 0.014))
        col = g.mix(g.mul(lime, 0.22), col, (0.26, 0.26, 0.24))
        col = g.mix(g.mul(low, 0.6), col, (0.018, 0.017, 0.015))
        col = g.mix(g.mul(scuff, 0.45), col, (0.008, 0.008, 0.008))
        col = g.mix(g.mul(seam, 0.65), col, (0.012, 0.012, 0.012))
        ao = g.n("AmbientOcclusion", samples=4)
        ao.inputs["Distance"].default_value = 0.22
        col = g.mix(g.mul(g.ramp(ao.outputs["AO"], 0.85, 0.35), g.ramp(g.noise(6, 5), 0.25, 0.6), 0.6), col, (0.010, 0.009, 0.008))
        g.set(Base_Color=col, Roughness=g.lerp(g.mul(run, 0.6), rough, 0.36))
        if g.b.inputs["Normal"].is_linked:
            g.set(Normal=g.bump(g.m("SUBTRACT", 1.0, seam), 0.7, 0.006, base=g.cur("Normal")))

    # ---- painted floor: trolley scuffs, dragged-chair arcs, dirt against the walls
    g = G(MATS["MAT_floor"])
    col, rough = g.cur("Base Color"), g.cur("Roughness")
    warp = g.n("VectorMath", operation="ADD")
    g.put(warp.inputs[0], g.pos)
    nn = g.n("TexNoise")
    g.put(nn.inputs["Vector"], g.mp(g.pos, (0.6, 0.6, 0.6)))
    g.put(warp.inputs[1], nn.outputs[1])
    v = warp.outputs[0]
    sc1 = g.ramp(g.noise(1.0, 3, 0.6, stretch=(1.3, 46, 1), v=v), 0.685, 0.715)
    sc2 = g.ramp(g.noise(1.0, 3, 0.6, stretch=(52, 1.7, 1), v=v, loc=(4, 4, 0)), 0.695, 0.72)
    scf = g.mul(g.m("MAXIMUM", sc1, sc2), g.ramp(g.noise(1.4, 3), 0.42, 0.58))
    ao = g.n("AmbientOcclusion", samples=4)
    ao.inputs["Distance"].default_value = 0.3
    edge_ = g.mul(g.ramp(ao.outputs["AO"], 0.92, 0.45), g.ramp(g.noise(5, 6, 0.7), 0.28, 0.6))
    spill = g.ramp(g.noise(1.1, 4, 0.55, loc=(6, 6, 0)), 0.62, 0.70)
    col = g.mix(g.mul(scf, 0.55), col, (0.010, 0.010, 0.010))
    col = g.mix(g.mul(edge_, 0.75), col, (0.020, 0.017, 0.013))
    col = g.mix(g.mul(spill, 0.18), col, (0.016, 0.018, 0.02))
    g.set(Base_Color=col, Roughness=g.lerp(g.mul(spill, 0.8), rough, 0.2))

    # ---- everything painted, powder-coated or plastic
    dress("MAT_metal_dark", 0.8, (0.20, 0.20, 0.20), 0.6, dust=0.35, scratch=0.35, seed=1)
    dress("MAT_metal", 0.6, (0.42, 0.42, 0.41), 0.7, dust=0.2, scratch=0.4, seed=2)
    dress("MAT_door", 0.9, (0.34, 0.34, 0.33), 0.7, scratch=0.5, seed=3)
    dress("MAT_prop", 0.8, (0.3, 0.3, 0.29), 0.7, dust=0.4, seed=4)
    dress("MAT_hazard_stripe", 0.8, (0.22, 0.22, 0.21), 0.7, scratch=0.6, seed=5)
    dress("MAT_desk_laminate", 0.55, (0.16, 0.13, 0.10), 0.45, dust=0.3, scratch=0.8, seed=6, metal_edge=0.0, smudge=0.2)
    dress("MAT_plastic_white", 0.0, dirt=0.6, grime=(0.16, 0.13, 0.09), seed=7)
    dress("MAT_paint_white", 0.0, dirt=0.25, grime=(0.2, 0.17, 0.12), seed=8)
    dress("MAT_paint_warm", 0.0, dirt=0.35, grime=(0.11, 0.085, 0.06), seed=9, smudge=0.06)
    dress("MAT_stainless", 0.0, dirt=0.3, scratch=0.8, seed=10)
    dress("MAT_brushed", 0.5, (0.7, 0.7, 0.7), 0.5, scratch=0.5, seed=11)
    dress("MAT_cinderblock", 0.0, dirt=0.4, grime=(0.17, 0.13, 0.085), seed=12, smudge=0.05)          # the tiles: grubby grout in the corners only
    dress("MAT_laminate_light", 0.5, (0.42, 0.36, 0.28), 0.4, (0.07, 0.05, 0.03), scratch=0.4, seed=13, metal_edge=0.0)
    dress("MAT_vct", 0.0, dirt=0.6, grime=(0.08, 0.06, 0.04), seed=14, scratch=0.3)
    for nm in ("MAT_binder_black", "MAT_bin_blue", "MAT_bio_yellow", "MAT_book_0", "MAT_book_1", "MAT_manila", "MAT_teabox"):
        dress(nm, 0.5, (0.3, 0.28, 0.24), 0.4, dust=0.2, seed=len(nm), metal_edge=0.0, radius=0.002)

    # ---- acoustic foam faced with cloth, each panel a little different
    g = G(MATS["MAT_acoustic"])
    rnd_ = g.n("ObjectInfo").outputs["Random"]
    x, y, z = g.sep(g.pos)
    u = g.m("ADD", x, y)
    weave = g.mul(g.m("SINE", g.mul(u, 2100.0)), g.m("SINE", g.mul(z, 2100.0)))
    tone = g.lerp(rnd_, 0.8, 1.25)
    base = g.mix(g.ramp(g.noise(3.2, 5, 0.6), 0.35, 0.7), (0.050, 0.057, 0.064), (0.078, 0.086, 0.094))
    mt = g.n("VectorMath", operation="SCALE")
    g.put(mt.inputs[0], base)
    g.put(mt.inputs["Scale"], tone)
    g.set(Base_Color=mt.outputs[0], Roughness=0.95, Normal=g.bump(weave, 0.25, 0.0006))
    dress("MAT_acoustic", 0.35, (0.15, 0.15, 0.15), 0.5, dust=0.5, radius=0.008, metal_edge=0.0, smudge=0)

    # ---- notice boards were chipboard; cork is dark and light granules
    g = G(MATS["MAT_cork"])
    for n_ in [n_ for n_ in g.nt.nodes if n_.type not in ("BSDF_PRINCIPLED", "OUTPUT_MATERIAL")]:
        g.nt.nodes.remove(n_)
    cell = g.n("TexVoronoi", feature="F1")
    g.put(cell.inputs["Vector"], g.pos)
    cell.inputs["Scale"].default_value = 260
    tone = g.sep(cell.outputs["Color"])
    col = g.mix(g.ramp(tone[0], 0.0, 1.0), (0.23, 0.115, 0.048), (0.42, 0.245, 0.115))
    col = g.mix(g.ramp(tone[1], 0.86, 0.9), col, (0.045, 0.022, 0.012))
    col = g.mix(g.ramp(g.noise(1.6, 5), 0.35, 0.75, 0, 0.4), col, (0.16, 0.085, 0.04))
    pin = g.ramp(g.voro(46), 0.055, 0.04)
    col = g.mix(pin, col, (0.02, 0.012, 0.008))
    g.set(Base_Color=col, Roughness=0.92, Normal=g.bump(g.m("SUBTRACT", tone[2], g.mul(pin, 3.0)), 0.35, 0.0012))

    # ---- interrogation table: brushed steel that thirty years of cuffs and cups have been dragged over
    g = G(MATS["MAT_table_steel"])
    brushed = g.noise(1.0, 4, 0.7, stretch=(5, 700, 5))
    fine = [g.ramp(g.noise(1.0, 2, 0.5, stretch=st, loc=lo, v=g.mp(g.pos, rot=(0, 0, ro))), 0.70, 0.745)
            for st, lo, ro in (((3, 260, 3), (1, 0, 0), 0.3), ((4, 330, 3), (5, 2, 0), -0.5), ((2.4, 200, 3), (9, 4, 0), 1.2), ((260, 3, 3), (2, 7, 0), 0.1))]
    scr = g.mul(g.m("MAXIMUM", g.m("MAXIMUM", fine[0], fine[1]), g.m("MAXIMUM", fine[2], fine[3])), g.ramp(g.noise(2.3, 3, 0.5, loc=(0, 3, 0)), 0.3, 0.6))
    x, y, z = g.sep(g.pos)
    rings = 0.0
    for cx, cy, rr in ((0.52, 0.06, 0.041), (0.60, -0.28, 0.038), (-0.55, -0.12, 0.043)):
        dx, dy = g.m("SUBTRACT", x, cx), g.m("SUBTRACT", y, cy)
        q = g.m("ABSOLUTE", g.m("SUBTRACT", g.m("SQRT", g.m("ADD", g.mul(dx, dx), g.mul(dy, dy))), rr))
        rings = g.m("MAXIMUM", g.ramp(q, 0.0032, 0.0012), rings)
    rings = g.mul(rings, g.ramp(g.noise(9, 3), 0.35, 0.55))
    # bar wear: a dull polished arc where the chain slides, in front of the restraint bar
    dx, dy = x, g.mul(g.m("SUBTRACT", y, 0.16), 1.7)
    rub = g.mul(g.ramp(g.m("SQRT", g.m("ADD", g.mul(dx, dx), g.mul(dy, dy))), 0.30, 0.08), g.ramp(g.noise(6, 5, 0.7), 0.3, 0.65))
    smear = g.ramp(g.noise(4.2, 6, 0.7), 0.35, 0.72)
    col = g.mix(g.ramp(brushed, 0.3, 0.7), (0.17, 0.18, 0.19), (0.26, 0.27, 0.28))
    col = g.mix(g.mul(smear, 0.5), col, (0.10, 0.10, 0.10))
    col = g.mix(g.mul(scr, 0.75), col, (0.50, 0.51, 0.52))
    col = g.mix(g.mul(rings, 0.6), col, (0.05, 0.035, 0.02))
    ro = g.m("ADD", g.lerp(smear, 0.30, 0.5), g.mul(rub, 0.16))
    g.set(Base_Color=col, Metallic=0.85, Roughness=ro, Normal=g.bump(g.m("SUBTRACT", g.mul(brushed, 0.15), scr), 0.22, 0.0008))
    dress("MAT_table_steel", 0.7, (0.5, 0.5, 0.5), 0.5, radius=0.005, smudge=0.0)

    # ---- ceiling panels: less of a white hole
    for nm, p in (("MAT_lamp_panel", 0.42), ("MAT_troffer", None), ("MAT_troffer_warm", None)):
        g = G(MATS[nm]) if nm in MATS else None
        if not g or not g.b:
            continue
        s = g.b.inputs["Emission Strength"]
        x, y, z = g.sep(g.pos)
        cells = g.m("MAXIMUM", g.ramp(g.m("ABSOLUTE", g.m("SUBTRACT", g.m("FRACT", g.mul(x, 40)), 0.5)), 0.36, 0.48), g.ramp(g.m("ABSOLUTE", g.m("SUBTRACT", g.m("FRACT", g.mul(y, 40)), 0.5)), 0.36, 0.48))
        dead = g.ramp(g.noise(240, 2, 0.5), 0.70, 0.74)
        k = p if p else s.default_value * 0.55
        g.set(Emission_Strength=g.mul(g.lerp(cells, 1.0, 0.7), g.lerp(dead, 1.0, 0.45), k))


# =====================================================================================================================
# 2. LIGHT
# =====================================================================================================================
def lights():
    steel, enamel = MATS["MAT_metal_dark"], plain("MAT_lamp_enamel", (0.022, 0.045, 0.038), 0.32)
    dress("MAT_lamp_enamel", 0.9, (0.3, 0.3, 0.3), 0.5, dust=0.5, seed=21, radius=0.003)
    white = plain("MAT_lamp_inside", (0.75, 0.76, 0.74), 0.5)
    bulb = plain("MAT_bulb", (0.9, 0.9, 0.9), 0.3, emit=(0.86, 0.94, 1.0), power=22)
    # the lamp the pool comes from: a short enamel pendant under the ceiling hub (there was light but no lamp)
    tube("Int04_Pendant_Rod", [(0, 0, 3.26), (0, 0, 3.03)], 0.011, LIT, steel, smooth=False)
    lathe("Int04_Pendant_Cap", [(0.0, 0.06), (0.03, 0.058), (0.042, 0.045), (0.045, 0.0), (0.052, -0.004)], LIT, enamel, Matrix.Translation((0, 0, 3.0)))
    lathe("Int04_Pendant_Shade", [(0.045, 0.0), (0.06, -0.012), (0.115, -0.045), (0.175, -0.095), (0.192, -0.118), (0.195, -0.126), (0.191, -0.127)], LIT, enamel, Matrix.Translation((0, 0, 3.0)), 48)
    lathe("Int04_Pendant_Inside", [(0.04, -0.004), (0.056, -0.016), (0.112, -0.049), (0.172, -0.099), (0.190, -0.126)], LIT, white, Matrix.Translation((0, 0, 3.0)), 48)
    b = lathe("Int04_Pendant_Bulb", [(0.0, -0.112), (0.018, -0.108), (0.030, -0.090), (0.031, -0.072), (0.018, -0.045), (0.014, -0.02)], LIT, bulb, Matrix.Translation((0, 0, 3.0)))
    b.visible_shadow = False
    for k in range(3):
        a = k * 2.094
        tube("Int04_Pendant_Guard", [(0.19 * math.cos(a) * (1 - 2 * s_), 0.19 * math.sin(a) * (1 - 2 * s_), 2.876 - 0.03 * (1 - (1 - 2 * s_) ** 2)) for s_ in [i / 8 for i in range(9)]],
             0.0022, LIT, steel)
    pool = O["Light_Table_Pool"]
    pool.location = (0.0, 0.02, 2.865)
    pool.rotation_euler = (Vector((0.0, 0.12, 0.8)) - pool.location).to_track_quat("-Z", "Y").to_euler()
    pool.data.energy, pool.data.spot_size, pool.data.spot_blend, pool.data.shadow_soft_size = 330, math.radians(98), 0.75, 0.05
    pool.data.color = (0.88, 0.94, 1.0)
    # fill: sky-blue, from the whole ceiling, so shadows keep their detail
    lamp("AREA", "Light_Int04_Fill", (0, 0, 3.22), 24, (0.60, 0.76, 1.0), (0, 0, 0), size=5.0)
    lamp("AREA", "Light_Int04_Up", (0, 0, 1.95), 32, (0.62, 0.78, 1.0), (0, 0, 3.4), size=3.4)                       # what the bright table sends up to the pipes
    for n_ in MATS["MAT_Haze_Interrogation"].node_tree.nodes:                        # the fill must not turn the air to milk
        if n_.type == "PRINCIPLED_VOLUME":
            n_.inputs["Density"].default_value = 0.0085
    power(r"^Light_CageLamp", 15.0, (0.66, 0.83, 1.0))
    # grazing light down each wall: edges on pipes, frames, conduit
    for k, (p, t) in enumerate((((-2.62, -1.4, 3.15), (-2.95, -0.2, 0.2)), ((2.62, 1.5, 3.15), (2.95, 0.2, 0.2)), ((-1.9, 2.6, 3.15), (-1.7, 2.95, 0.3)), ((1.9, 2.6, 3.15), (2.1, 2.95, 0.3)),
                                ((-1.4, -2.55, 3.1), (-1.2, -2.95, 0.3)), ((2.45, -2.5, 3.15), (2.2, -2.95, 0.4)))):
        lamp("SPOT", f"Light_Int04_Graze_{k}", p, 34, (0.62, 0.80, 1.0), t, size=0.03, cone=105, blend=1.0)
    power(r"^Light_049_Rim", 60.0)
    lamp("SPOT", "Light_049_Edge", (-1.7, 2.2, 2.4), 34, (0.5, 0.72, 1.0), (0, 1.0, 1.15), size=0.05, cone=34)
    lamp("SPOT", "Light_049_Face", (0.35, -1.7, 1.15), 4.5, (0.80, 0.90, 1.0), (0, 0.95, 1.2), size=0.25, cone=26, blend=1.0)  # bounce off the interviewer's side
    # practicals on the panels
    power(r"^Light_Panel_Blue", 1.5)
    power(r"^Light_Panel_Amber", 1.3)
    power(r"^Light_Door_Red", 0.9)
    power(r"^Light_Door_Green", 0.9)
    power(r"^Light_049_Eye", 0.0)
    # the corridor side of Door 04-A was a black slab
    lamp("SPOT", "Light_Hall_DoorLeaf", (-0.4, -4.9, 2.55), 26, (0.78, 0.95, 0.92), (0.9, -3.6, 1.2), size=0.06, cone=70, blend=0.9)
    lamp("SPOT", "Light_Hall_Bulkhead", (1.5, -4.4, 2.45), 20, (0.78, 0.94, 0.92), (3.4, -4.4, 1.1), size=0.08, cone=95, blend=1.0)
    lamp("AREA", "Light_Hall_Fill", (4.0, -4.38, 2.45), 22, (0.72, 0.88, 0.9), (4.0, -4.38, 0), size=20.0, size_y=1.6)

    # ---- operations room: the screens, two dim panels and the desk lamps; no tint
    power(r"^Ops_Light_", 7.0, (1.0, 0.95, 0.88), True)
    power(r"^Light_Ops_CCTV", 5.5, (0.74, 0.87, 1.0), True)
    power(r"^Light_Ops_Console", 2.6, (0.80, 0.90, 1.0), True)
    power(r"^Ops_DeskLamp_Light", 9.0, (1.0, 0.76, 0.48), True)
    power(r"^Ops_RackGlow", 0.5, (0.45, 1.0, 0.65), True)
    lamp("AREA", "Light_Ops_Fill", (0, 5.1, 2.8), 27, (0.86, 0.93, 1.0), (0, 5.1, 0), size=4.0)
    # ---- booth
    power(r"^Sec_Booth_Light", 9.0, (0.95, 0.97, 1.0), True)
    power(r"^Light_Booth_Screens", 2.2, (0.76, 0.88, 1.0), True)
    lamp("AREA", "Light_Booth_Fill", (4.65, -1.9, 2.5), 13, (0.88, 0.94, 1.0), (4.65, -1.9, 0), size=1.8)
    lamp("AREA", "Light_Booth_Locker", (3.85, -1.75, 2.35), 4, (0.90, 0.96, 1.0), (4.75, -1.15, 1.2), size=0.5)
    s = G(MATS["MAT_rec_red"]).b.inputs["Emission Strength"]                          # the sign read as pink paper
    s.default_value *= 0.30
    power(r"^Smith_DeskLamp_Light", 12.0, None, True)
    power(r"^(Smith|Break)_Troffer", None, None, True)


# =====================================================================================================================
# 3. SCREENS
# =====================================================================================================================
SCREENS = [(r"^Ops_Monitor_\d+_Screen", ["INT04_SW", "INT04_TABLE", "INT04_NE", "INT04_DOOR"], ""),
           (r"^Ops_CCTV_\d+", ["HALL_DOOR", "HALL_WEST", "HALL_EAST", "CHECKPOINT", "BREAK", "BOOTH"], "_sq"),
           (r"^Sec_Monitor_\d+_Screen", ["HALL_DOOR", "CHECKPOINT"], ""),
           (r"^Sec_WallScreen_\d+", ["HALL_WEST", "INT04_SW", "HALL_EAST", "BREAK"], "")]


def feed_file(name):
    for p in (TEX / "feeds" / f"{name}.jpg", HERE / "tex" / "feeds" / name / "f0001.jpg"):
        if p.exists():
            return p
    print("NO FEED PICTURE", name)


def feed_mat(name, shape):
    k = f"MAT_feed_{name}{shape}"
    m = MATS.get(k)
    if m:
        m.node_tree.nodes.clear()
    else:
        m = MATS.new(k)
        m.use_nodes = True
        m.node_tree.nodes.clear()
    g = G(m)
    uv = g.n("TexCoord").outputs["UV"]
    sx = 0.604 if shape else 1.0                                  # a 5:4 tube shows the middle of a 16:9 picture
    t = g.image(feed_file(name), g.mp(uv, (sx, 1, 1), ((1 - sx) / 2, 0, 0)))
    t.image.name = "feed_" + name
    hud = g.image(TEX / f"hud_{name}{shape}.png", uv)
    x, y, _ = g.sep(uv)
    hs = g.n("HueSaturation")
    hs.inputs["Saturation"].default_value = 0.6
    g.put(hs.inputs["Color"], t.outputs["Color"])
    col = g.mix(0.16, hs.outputs["Color"], (0.10, 0.16, 0.17))    # lifted blacks: a tube is never black
    col = g.mix(1.0, col, (0.86, 1.0, 0.98), "MULTIPLY")
    col = g.mix(hud.outputs["Alpha"], col, hud.outputs["Color"])
    line = g.ramp(g.m("SINE", g.mul(y, math.pi * 2 * 135)), -1, 1, 0.62, 1.0)
    roll = g.ramp(g.m("ABSOLUTE", g.m("SUBTRACT", y, 0.36)), 0.0, 0.07, 1.16, 1.0)
    vx, vy = g.m("SUBTRACT", x, 0.5), g.m("SUBTRACT", y, 0.5)
    vig = g.ramp(g.m("ADD", g.mul(vx, vx), g.mul(vy, vy)), 0.16, 0.5, 1.0, 0.45)
    glass = g.n("BsdfPrincipled")
    g.b = glass
    dust = g.ramp(g.noise(30, 5, 0.7), 0.5, 0.75)
    g.set(Base_Color=(0.006, 0.007, 0.008), Roughness=g.lerp(dust, 0.12, 0.34), Emission_Color=col, Emission_Strength=g.mul(line, roll, vig, 1.0))
    out = g.n("OutputMaterial")
    g.put(out.inputs["Surface"], glass.outputs[0])
    return m


def screens():
    shown = []
    for pat, order, shape in SCREENS:
        obs = sorted((o for o in O if o.type == "MESH" and re.match(pat, o.name)), key=lambda o: o.name)
        for i, o in enumerate(obs):
            o.data.materials.clear()
            o.data.materials.append(feed_mat(order[i % len(order)], shape))
            shown.append(o.name)
    print("SCREENS", len(shown))


def render_feeds(samples):
    """One picture from every ceiling camera of the finished set. The rooms that hold screens are taken last, so the
    screens inside those pictures already play."""
    r, sc = SC.render, SC
    keep = (r.resolution_x, r.resolution_y, r.resolution_percentage, r.filepath, r.image_settings.file_format, r.image_settings.quality, sc.camera, sc.cycles.samples,
            sc.view_settings.exposure, sc.cycles.device, r.use_persistent_data, sc.frame_current)
    p = bpy.context.preferences.addons["cycles"].preferences
    p.compute_device_type = "OPTIX"
    p.get_devices()
    for d in p.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising = "GPU", samples, True
    r.resolution_x, r.resolution_y, r.resolution_percentage, r.use_stamp = 960, 540, 100, False
    r.image_settings.file_format, r.image_settings.quality = "JPEG", 92
    haze = [o for o in O if o.name.startswith("Haze_") and not o.hide_render]
    marks = [(m, m.camera) for m in sc.timeline_markers if m.camera]
    for m, _ in marks:
        m.camera = None
    for o in haze:
        o.hide_render = True
    (TEX / "feeds").mkdir(parents=True, exist_ok=True)
    late = ["BOOTH", "OBSERVATION"]
    for part in ([n for n in CAMS if n not in late], late):
        for n in part:
            sc.camera = O["FEED_" + n]
            sc.view_settings.exposure = keep[8] + (0.5 if n not in ("BREAK", "OFFICE") else -0.5)
            r.filepath = str(TEX / "feeds" / f"{n}.jpg")
            if not Path(r.filepath).exists():                          # rerun after a lost card: finished pictures are kept
                try:
                    bpy.ops.render.render(write_still=True)
                except RuntimeError as e:
                    print("FEED FAILED", n, str(e)[:80], flush=True)
                    break
            print("FEED", n, flush=True)
        for im in [im for im in bpy.data.images if im.name.startswith("feed_")]:
            bpy.data.images.remove(im)
        screens()
    for o in haze:
        o.hide_render = False
    for m, c in marks:
        m.camera = c
    (r.resolution_x, r.resolution_y, r.resolution_percentage, r.filepath, r.image_settings.file_format, r.image_settings.quality, sc.camera, sc.cycles.samples,
     sc.view_settings.exposure, sc.cycles.device, r.use_persistent_data) = keep[:11]


# =====================================================================================================================
# 4. SCP-049
# =====================================================================================================================
def doctor():
    c = sub("SCP049")
    body = O["SCP049_Body_seated"]
    mat = body.data.materials[0].copy()
    mat.name = "MAT_049_body"
    for o in O:
        if o.name.startswith("SCP049_") and o.type == "MESH" and o.data.materials and o.data.materials[0] and o.data.materials[0].name.startswith("Material_0.014"):
            o.data.materials[0] = mat
    for n in ("SCP049_EyeGlow_L", "SCP049_EyeGlow_R"):
        O.remove(O[n])
    for o in O:
        if o.name.startswith("SCP049_lid_lower"):                 # loose rig lids stood out of the sockets as black slivers
            o.hide_render = o.hide_viewport = True
    g = G(mat)
    tex = next(n for n in g.nt.nodes if n.type == "TEX_IMAGE" and n.outputs["Color"].links and n.outputs["Color"].links[0].to_socket.name == "Base Color")
    tcol, trough, tmetal, tn = g.cur("Base Color"), g.cur("Roughness"), g.cur("Metallic"), g.cur("Normal")
    p = g.obj()                                                   # object space: the same on any copy that is moved
    x, y, z = g.sep(p)
    bw = g.n("RGBToBW")
    g.put(bw.inputs[0], tex.outputs["Color"])
    lum = bw.outputs[0]
    ao = g.n("AmbientOcclusion", samples=6)
    ao.inputs["Distance"].default_value = 0.03
    cav = g.ramp(ao.outputs["AO"], 0.85, 0.25)
    point_ = g.n("NewGeometry").outputs["Pointiness"]

    def near(cx, cy, cz, r0, r1, sy=1.0):
        a, b, d = g.m("SUBTRACT", x, cx), g.mul(g.m("SUBTRACT", y, cy), sy), g.m("SUBTRACT", z, cz)
        return g.ramp(g.m("SQRT", g.m("ADD", g.m("ADD", g.mul(a, a), g.mul(b, b)), g.mul(d, d))), r1, r0)

    # ---- mask: old bone. Pores, age cracks, brown stain in the hollows and down the beak
    bone = g.mul(g.ramp(lum, 0.05, 0.16), g.ramp(z, 1.13, 1.16), g.ramp(y, 0.06, 0.0))
    warp = g.n("VectorMath", operation="ADD")
    wn = g.n("TexNoise")
    g.put(wn.inputs["Vector"], p)
    wn.inputs["Scale"].default_value = 22
    sc_ = g.n("VectorMath", operation="SCALE")
    g.put(sc_.inputs[0], wn.outputs[1])
    sc_.inputs["Scale"].default_value = 0.045
    g.put(warp.inputs[0], p)
    g.put(warp.inputs[1], sc_.outputs[0])
    wp = warp.outputs[0]
    crack = g.mul(g.ramp(g.voro(19, "DISTANCE_TO_EDGE", v=wp), 0.011, 0.002), g.ramp(g.noise(9, 3, 0.5, v=p), 0.50, 0.62))
    hair = g.mul(g.ramp(g.voro(64, "DISTANCE_TO_EDGE", v=wp), 0.035, 0.008), g.ramp(g.noise(14, 3, 0.5, v=p, loc=(3, 3, 3)), 0.5, 0.62))
    pore = g.mul(g.ramp(g.voro(420, v=p), 0.30, 0.16), g.ramp(g.noise(26, 3, 0.6, v=p), 0.42, 0.6))
    stain = g.ramp(g.noise(13, 7, 0.72, v=p, stretch=(1, 1, 0.45)), 0.42, 0.72)
    tip = g.ramp(z, 1.31, 1.19)
    ivory = g.mix(1.0, tcol, (0.80, 0.69, 0.51), "MULTIPLY")
    b_ = g.mix(g.mul(stain, 0.62), ivory, (0.20, 0.125, 0.062))
    b_ = g.mix(g.mul(tip, 0.5, g.ramp(g.noise(30, 5, v=p), 0.25, 0.65)), b_, (0.085, 0.05, 0.03))
    b_ = g.mix(g.mul(cav, 0.85), b_, (0.050, 0.030, 0.018))
    b_ = g.mix(g.mul(hair, 0.65), b_, (0.07, 0.042, 0.026))
    b_ = g.mix(g.mul(crack, 0.95), b_, (0.018, 0.011, 0.008))
    b_ = g.mix(g.mul(pore, 0.6), b_, (0.085, 0.052, 0.032))
    b_r = g.m("ADD", g.lerp(stain, 0.46, 0.72), g.mul(crack, 0.3))
    b_h = g.m("SUBTRACT", g.mul(g.noise(120, 4, 0.6, v=p), 0.25), g.m("ADD", g.m("ADD", g.mul(pore, 0.45), g.mul(hair, 0.35)), crack))

    # ---- hands: black leather gloves (the skin texture read as melted wax)
    glove = g.mul(g.ramp(lum, 0.045, 0.10), g.ramp(z, 0.90, 0.88), g.ramp(y, -0.14, -0.19))
    grain_ = g.voro(700, v=p)
    crease = g.ramp(g.noise(90, 5, 0.7, v=p, stretch=(1, 1, 2.2)), 0.35, 0.7)
    rubd = g.mul(g.ramp(point_, 0.505, 0.56), g.ramp(g.noise(60, 4, 0.7, v=p), 0.35, 0.65))
    gl = g.mix(crease, (0.014, 0.012, 0.011), (0.030, 0.026, 0.023))
    gl = g.mix(g.mul(rubd, 0.45), gl, (0.070, 0.052, 0.038))
    gl_r = g.lerp(rubd, 0.43, 0.58)
    gl_h = g.m("ADD", g.mul(grain_, 0.22), g.mul(crease, 0.5))

    # ---- robe: heavy wool over the Meshy leather: weave, nap, rubbed hems, dust on the shoulders
    cloth = g.mul(g.ramp(z, 0.855, 0.875), g.m("SUBTRACT", 1.0, bone))
    th = 2 * math.pi / 0.0021
    weave = g.mul(g.m("SINE", g.mul(g.m("ADD", x, g.mul(y, 0.6)), th)), g.m("SINE", g.mul(g.m("ADD", z, g.mul(y, 0.5)), th)))
    slub = g.noise(1.0, 3, 0.6, stretch=(60, 60, 900), v=p)
    worn = g.mul(g.ramp(point_, 0.51, 0.57), g.ramp(g.noise(40, 5, 0.7, v=p), 0.32, 0.6))
    label = g.mul(g.ramp(lum, 0.10, 0.2), g.ramp(z, 1.13, 1.11))
    wool = g.mix(g.ramp(g.noise(7, 6, 0.65, v=p), 0.3, 0.72), (0.0032, 0.0034, 0.0039), (0.0082, 0.0082, 0.0086))
    wool = g.mix(g.mul(g.ramp(slub, 0.55, 0.75), 0.4), wool, (0.020, 0.019, 0.018))
    wool = g.mix(g.mul(worn, 0.7), wool, (0.058, 0.048, 0.037))
    up = g.ramp(g.sep(g.n("NewGeometry").outputs["Normal"])[2], 0.35, 0.95)
    wool = g.mix(g.mul(up, g.ramp(g.noise(24, 6, 0.75, v=p), 0.45, 0.75), 0.35), wool, (0.075, 0.070, 0.062))
    wool = g.mix(g.mul(cav, 0.6), wool, (0.006, 0.006, 0.006))
    wool = g.mix(g.mul(label, 0.8), wool, (0.34, 0.33, 0.30))

    # ---- eyes: dark and wet, set back in shadow, with something very dim a long way in
    soc = eye = glow = None
    for sx in (-1, 1):
        s1, e1, g1 = near(0.0445 * sx, -0.112, 1.3595, 0.019, 0.027), near(0.0445 * sx, -0.112, 1.3595, 0.0145, 0.0165, 0.6), near(0.0435 * sx, -0.118, 1.3575, 0.0005, 0.0050, 0.3)
        soc, eye, glow = (s1, e1, g1) if soc is None else (g.m("MAXIMUM", soc, s1), g.m("MAXIMUM", eye, e1), g.m("MAXIMUM", glow, g1))

    col = g.mix(cloth, tcol, wool)
    rough = g.lerp(cloth, trough, 0.93)
    col, rough = g.mix(glove, col, gl), g.lerp(glove, rough, gl_r)
    col, rough = g.mix(bone, col, b_), g.lerp(bone, rough, b_r)
    col = g.mix(g.mul(soc, 0.88), col, (0.012, 0.009, 0.008))
    col = g.mix(eye, col, (0.0025, 0.0025, 0.003))
    rough = g.lerp(eye, rough, 0.035)
    h = g.lerp(cloth, 0.0, g.m("ADD", g.mul(weave, 0.5), g.mul(slub, 0.5)))
    h = g.lerp(glove, h, gl_h)
    h = g.lerp(bone, h, g.mul(b_h, 1.3))
    h = g.lerp(eye, h, 0.0)
    nm = tn.node if isinstance(tn, bpy.types.NodeSocket) else None
    if nm and nm.type == "NORMAL_MAP":
        g.put(nm.inputs["Strength"], g.lerp(eye, g.lerp(glove, 1.0, 0.55), 0.0))
    g.set(Base_Color=col, Roughness=rough, Metallic=g.lerp(g.m("MAXIMUM", g.m("MAXIMUM", cloth, glove), g.m("MAXIMUM", bone, eye)), tmetal, 0.0),
          Normal=g.bump(h, 0.55, 0.0007, base=tn), Sheen_Weight=g.mul(cloth, 0.05), Sheen_Roughness=0.5, Coat_Weight=eye, Coat_Roughness=0.02,
          Subsurface_Weight=g.mul(bone, 0.12), Subsurface_Radius=(0.5, 0.3, 0.18), Subsurface_Scale=0.004,
          Emission_Color=(0.55, 0.80, 1.0), Emission_Strength=g.mul(glow, 0.10))

    # ---- glove seams: welts and stitches laid on the hands by projecting lines from where the interviewer sits
    dg = bpy.context.evaluated_depsgraph_get()
    cam, look, f = Vector((0.0, 0.1, 1.35)), Vector((0, 0.75, 0.82)), 45 / 36
    R = (look - cam).to_track_quat("-Z", "Y").to_matrix()
    inv = body.matrix_world.inverted()
    thread, welt = plain("MAT_glove_thread", (0.16, 0.135, 0.10), 0.85), plain("MAT_glove_welt", (0.018, 0.015, 0.014), 0.5)

    def hit(u, v):                                                # u, v on a 960 x 540 view from that point
        d = R @ Vector(((u - 480) / 960 / f, (270 - v) / 960 / f, -1)).normalized()
        ok, q, nrm, _ = body.ray_cast(inv @ cam, inv.to_3x3() @ d)
        return (body.matrix_world @ q, (body.matrix_world.to_3x3() @ nrm).normalized()) if ok else None

    lines = [[(258, 336), (292, 332), (330, 333), (368, 341), (398, 350)],                                       # along the thumb
             [(238, 408), (262, 440), (300, 468), (344, 474), (388, 466), (420, 446)],                           # along the first finger
             [(243, 352), (272, 362), (300, 372)], [(236, 372), (264, 386), (292, 400)], [(236, 394), (262, 412), (286, 430)]]  # three darts on the back
    made = 0
    for flip in (False, True):
        for k, ln in enumerate(lines):
            pts = []
            for (u0, v0), (u1, v1) in zip(ln, ln[1:]):
                m_ = max(2, int(math.hypot(u1 - u0, v1 - v0) / 2.6))
                for i in range(m_):
                    t = i / m_
                    u = u0 + (u1 - u0) * t
                    h_ = hit(960 - u if flip else u, v0 + (v1 - v0) * t)
                    if h_ and h_[0].z < 0.9 and (not pts or (h_[0] - pts[-1][0]).length < 0.012):
                        pts.append(h_)
            if len(pts) < 4:
                continue
            made += 1
            tube(f"SCP049_GloveWelt_{made}", [q + n_ * 0.0004 for q, n_ in pts[::2]], 0.0011 if k < 2 else 0.0016, c, welt)
            for i in range(0, len(pts) - 1, 2):
                q, n_ = pts[i]
                d = (pts[i + 1][0] - q)
                side = n_.cross(d.normalized()) * 0.0028
                for sg in (1, -1) if k >= 2 else (1,):
                    a_, b_2 = q + side * sg + n_ * 0.0007, q + side * sg + d * 0.75 + n_ * 0.0007
                    tube(f"SCP049_GloveStitch_{made}", [a_, (a_ + b_2) / 2 + n_ * 0.0004, b_2], 0.00045, c, thread, res=2)
    print("GLOVE seams", made)


# =====================================================================================================================
# 5. PROPS
# =====================================================================================================================
def boxes(name, items, c, mat, bevel=0.0, mw=None):
    """many boxes in one object"""
    bm = bmesh.new()
    for lo, hi in items:
        r = bmesh.ops.create_cube(bm, size=1.0)
        for v in r["verts"]:
            v.co = Vector([lo[i] + (v.co[i] + 0.5) * (hi[i] - lo[i]) for i in range(3)])
        if bevel:
            es = {e for v in r["verts"] for e in v.link_edges}
            bmesh.ops.bevel(bm, geom=list(es), offset=bevel, segments=2, profile=0.7, affect="EDGES", clamp_overlap=True)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = link(name, me, c, mat, mw, smooth=bool(bevel))
    if bevel:
        o.modifiers.new("WN", "WEIGHTED_NORMAL").keep_sharp = True
    return o


def merge_into(target, objs):
    """the evaluated shapes of `objs`, moved into `target`'s own space, become its mesh; `objs` are removed"""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    bm, mats = bmesh.new(), []
    inv = target.matrix_world.inverted()
    for o in objs:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
        me.transform(inv @ o.matrix_world)
        idx = []
        for m in o.data.materials:
            if m not in mats:
                mats.append(m)
            idx.append(mats.index(m))
        for p in me.polygons:
            p.material_index = idx[min(p.material_index, len(idx) - 1)]
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
    me = bpy.data.meshes.new(target.name)
    bm.to_mesh(me)
    bm.free()
    if inv.determinant() < 0:
        me.flip_normals()
    for m in mats:
        me.materials.append(m)
    target.data = me
    for o in objs:
        O.remove(o)


def superring(bm, cx, cy, hx, hy, n, z, seg=56):
    out = []
    for k in range(seg):
        a = 2 * math.pi * k / seg
        ca, sa = math.cos(a), math.sin(a)
        r = (abs(ca) ** n + abs(sa) ** n) ** (-1 / n)
        out.append(bm.verts.new((cx + hx * r * ca, cy + hy * r * sa, z)))
    return out


def snack_bag(name, idx, w, h, c, mw, puff=0.022):
    """a pillow bag: crimped ends, puffed middle, creased film"""
    n, m_ = 12, 16
    vs, fs, uv = [], [], []
    u0, v0 = idx % 4 / 4, 1 - (idx // 4 + 1) / 3
    for side in (1, -1):
        for j in range(m_ + 1):
            for i in range(n + 1):
                u, v = i / n, j / m_
                e = max(0, math.sin(math.pi * u)) ** 0.55 * max(0, math.sin(math.pi * min(1, max(0, (v - 0.07) / 0.86)))) ** 0.5
                crease = 0.10 * mnoise.noise(Vector((u * 5 + idx, v * 6, side * 3.0))) * e
                crimp = 0.0007 * math.sin(v * 420) if v < 0.07 or v > 0.93 else 0
                pinch = 1 - 0.07 * e
                vs.append(((u - 0.5) * w * pinch, (v - 0.5) * h, side * (puff * (e + crease) + 0.0006) + crimp))
                uv.append((u0 + u / 4, v0 + v / 3))
    k = (n + 1) * (m_ + 1)
    for s in (0, 1):
        for j in range(m_):
            for i in range(n):
                a = s * k + j * (n + 1) + i
                f = (a, a + 1, a + n + 2, a + n + 1)
                fs.append(f if s == 0 else tuple(reversed(f)))
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    l_ = me.uv_layers.new(name="UVMap")
    for p in me.polygons:
        for li, vi in zip(p.loop_indices, p.vertices):
            l_.data[li].uv = uv[vi]
    foil = MATS.get("MAT_print_snacks")
    if not foil:
        foil = print_mat("snacks", 0.28)
        G(foil).set(Coat_Weight=0.6, Coat_Roughness=0.12)
    return link(name, me, c, foil, mw, smooth=True)


def pen(name, c, mw, col=(0.02, 0.03, 0.14)):
    mat = plain(f"MAT_pen_{name}", col, 0.3)
    lathe(name, [(0.0, -0.072), (0.0007, -0.071), (0.0035, -0.058), (0.0042, -0.054), (0.0042, 0.05), (0.0046, 0.052), (0.0046, 0.066), (0.002, 0.068), (0.002, 0.074), (0.0, 0.074)], c, mat, mw, 16)
    boxes(name + "_Clip", [((0.0044, -0.0012, 0.016), (0.0056, 0.0012, 0.062))], c, "MAT_stainless", 0, mw)


def paper_cup(name, c, loc, h=0.095, r=0.040, col=(0.62, 0.60, 0.55), drink=True):
    mw = Matrix.Translation(loc)
    m = plain("MAT_papercup_" + name, col, 0.7)
    lathe(name, [(r * 0.70, 0.0), (r * 0.70, 0.003), (r * 0.985, h - 0.004), (r * 1.03, h - 0.003), (r * 1.03, h), (r * 0.965, h - 0.001), (r * 0.66, 0.005), (0, 0.005)], c, m, mw)
    if drink:
        lathe(name + "_Coffee", [(0.0, h * 0.6), (r * 0.86, h * 0.6)], c, "MAT_coffee", mw)


def gooseneck(name, c, base, head, watts, col=(0.10, 0.13, 0.12)):
    """small metal desk lamp on a bent neck, with its own warm light"""
    m = plain(f"MAT_lamp_{name}", col, 0.38, 0.1)
    dress(m.name, 0.9, (0.35, 0.34, 0.32), 0.5, dust=0.5, radius=0.002, seed=33)
    base, head = Vector(base), Vector(head)
    lathe(name + "_Base", [(0.062, 0), (0.064, 0.006), (0.060, 0.014), (0.030, 0.021), (0.012, 0.028), (0.010, 0.045), (0.0, 0.045)], c, m, Matrix.Translation(base))
    top = Vector((base.x, base.y, head.z + 0.12))
    tube(name + "_Neck", [base + Vector((0, 0, 0.03)), base.lerp(top, 0.6), top, top.lerp(head, 0.6) + Vector((0, 0, 0.09)), head + Vector((0, 0, 0.055))], 0.0055, c, "MAT_metal", res=12)
    tilt = Matrix.Translation(head)
    lathe(name + "_Shade", [(0.0, 0.066), (0.016, 0.064), (0.020, 0.05), (0.030, 0.038), (0.052, 0.002), (0.058, -0.016), (0.0555, -0.016), (0.049, 0.002), (0.027, 0.036), (0.0, 0.04)], c, m, tilt)
    b = lathe(name + "_Bulb", [(0.0, -0.006), (0.014, -0.002), (0.019, 0.010), (0.014, 0.026), (0.0, 0.034)], c, plain("MAT_bulb_warm", (0.9, 0.8, 0.6), 0.3, emit=(1.0, 0.72, 0.42), power=14), tilt)
    b.visible_shadow = False
    lamp("SPOT", f"Light_{name}", head + Vector((0, 0, 0.0)), watts, (1.0, 0.74, 0.46), head - Vector((0, 0, 1)), size=0.02, cone=128, blend=0.5)
    tube(name + "_Flex", [base + Vector((-0.055, -0.02, 0.006)), base + Vector((-0.10, -0.05, 0.004)), base + Vector((-0.12, -0.09, 0.004))], 0.0028, c, "MAT_ink")


def sticky(k, c, mw, s=0.066):
    return paper(f"Sticky_{k}", f"sticky_{k}", s, s, mw, c, curl=0.012, seed=k + 3, n=6)


# ---- interrogation table -----------------------------------------------------------------------------------------------
def table():
    c = sub("INT04")
    z = 0.8
    black, grey = plain("MAT_rec_black", (0.018, 0.018, 0.020), 0.42), plain("MAT_rec_silver", (0.42, 0.42, 0.41), 0.34, 0.8)
    dress("MAT_rec_black", 0.7, (0.14, 0.14, 0.14), 0.3, dust=0.25, radius=0.002, metal_edge=0.0, scratch=0.3, seed=41)
    mw = Matrix.Translation((0.40, -0.18, z)) @ Matrix.Rotation(math.radians(-14), 4, "Z")
    box("Rec_Body", (-0.072, -0.130, 0.003), (0.072, 0.130, 0.044), c, black, 0.005, mw)
    boxes("Rec_Feet", [((x - 0.006, y - 0.006, 0), (x + 0.006, y + 0.006, 0.004)) for x in (-0.055, 0.055) for y in (-0.11, 0.11)], c, "MAT_ink", 0, mw)
    box("Rec_Lid", (-0.056, -0.052, 0.043), (0.056, 0.026, 0.0475), c, grey, 0.002, mw)
    box("Rec_Window", (-0.040, -0.034, 0.047), (0.040, 0.010, 0.0485), c, plain("MAT_rec_window", (0.02, 0.02, 0.022), 0.08, Coat_Weight=1.0), 0.0008, mw)
    for x in (-0.021, 0.021):
        lathe("Rec_Reel", [(0.0, 0.0492), (0.0085, 0.0492), (0.0085, 0.0484)], c, "MAT_paint_white", mw @ Matrix.Translation((x, -0.012, 0)), 12)
        boxes("Rec_ReelSpoke", [((-0.0075, -0.001, 0.0491), (0.0075, 0.001, 0.0495)), ((-0.001, -0.0075, 0.0491), (0.001, 0.0075, 0.0495))], c, black, 0, mw @ Matrix.Translation((x, -0.012, 0)))
    dots = [((-0.052 + i * 0.0075, 0.042 + j * 0.0075, 0.0436), (-0.049 + i * 0.0075, 0.045 + j * 0.0075, 0.0446)) for i in range(15) for j in range(10)]
    boxes("Rec_Grille", dots, c, "MAT_ink", 0, mw)
    for k in range(6):
        down = 0.004 if k in (0, 1) else 0.0                              # record and play are pressed
        box("Rec_Key", (-0.060 + k * 0.0205, -0.126, 0.040), (-0.0415 + k * 0.0205, -0.098, 0.0525 - down), c, "MAT_switch_red" if k == 0 else grey, 0.0015, mw)
    boxes("Rec_LED", [((0.052, 0.036, 0.0440), (0.057, 0.040, 0.0462))], c, plain("MAT_rec_led", (0.4, 0.01, 0.01), 0.3, emit=(1, 0.06, 0.03), power=9), 0, mw)
    text("Rec_Name", "SONEX", 0.011, c, "MAT_paint_white", mw @ Matrix.Translation((-0.034, 0.122, 0.0443)))
    tube("Rec_Handle", [mw @ Vector(p) for p in ((-0.066, 0.131, 0.024), (-0.066, 0.152, 0.024), (-0.05, 0.160, 0.024), (0.05, 0.160, 0.024), (0.066, 0.152, 0.024), (0.066, 0.131, 0.024))], 0.004, c, black)
    # stand microphone turned to the subject, its lead run back to the recorder
    mb = Vector((0.16, 0.02, z))
    lathe("Mic_Base", [(0.034, 0), (0.035, 0.006), (0.030, 0.011), (0.008, 0.014), (0.0, 0.014)], c, black, Matrix.Translation(mb))
    d = (Vector((0, 0.9, 1.15)) - (mb + Vector((0, 0, 0.06)))).normalized()
    tube("Mic_Stem", [mb + Vector((0, 0, 0.012)), mb + Vector((0, 0, 0.045)), mb + Vector((0, 0.004, 0.062))], 0.003, c, "MAT_metal")
    mm = basis(mb + Vector((0, 0.004, 0.062)), d)
    lathe("Mic_Body", [(0.0, -0.030), (0.009, -0.029), (0.010, 0.030), (0.0125, 0.034)], c, black, mm)
    lathe("Mic_Head", [(0.0125, 0.034), (0.0135, 0.046), (0.010, 0.058), (0.0, 0.062)], c, plain("MAT_mic_mesh", (0.25, 0.25, 0.25), 0.5, 0.9), mm)
    tail = mm @ Vector((0, 0, -0.03))
    tube("Mic_Lead", [tail, tail + Vector((0.0, -0.03, -0.03)), (0.17, -0.06, z + 0.0035), (0.22, -0.13, z + 0.003), (0.28, -0.08, z + 0.003), (0.305, -0.12, z + 0.003), (0.322, -0.16, z + 0.016), (0.331, -0.165, z + 0.02)], 0.0022, c, "MAT_ink", res=10)
    # the file: a worn card folder with the session sheet half out, a pen across it
    fm = Matrix.Translation((-0.14, -0.22, z)) @ Matrix.Rotation(math.radians(7), 4, "Z")
    box("File_Back", (-0.165, -0.118, 0.0002), (0.165, 0.118, 0.0012), c, "MAT_manila", 0, fm)
    for k, (st, dx, r) in enumerate((("logsheet", 0.03, 2.0), ("protocol", 0.044, -1.4), ("notice_memo", 0.022, 0.6))):
        paper(f"File_Sheet_{k}", st, 0.21, 0.297, fm @ Matrix.Translation((dx, 0.0, 0.0014 + 0.0012 * k)) @ Matrix.Rotation(math.radians(90 + r), 4, "Z"), c, curl=0.004, seed=k)
    cov = paper("File_Cover", "folder_int04", 0.33, 0.236, fm @ Matrix.Translation((0, 0, 0.0062)), c, curl=0.010, seed=9)
    cov.modifiers.new("T", "SOLIDIFY").thickness = 0.0008
    pen("Int04_Pen", c, Matrix.Translation((-0.085, -0.265, z + 0.0125)) @ Matrix.Rotation(math.radians(58), 4, "Z") @ Matrix.Rotation(math.radians(90), 4, "X"))
    paper("Int04_Notes", "protocol", 0.21, 0.297, Matrix.Translation((-0.47, -0.20, z)) @ Matrix.Rotation(math.radians(-12), 4, "Z"), c, curl=0.008, seed=15)
    paper_cup("Int04_Cup", c, (0.60, -0.28, z))



# ---- telephones: the models had torn shells and a sliver of cradle welded to the handset ------------------------------------
def phones():
    c = sub("PHONES")
    red = plain("MAT_phone_red", (0.44, 0.018, 0.012), 0.36, Coat_Weight=0.3, Coat_Roughness=0.2)
    g = G(red)
    chip = g.ramp(g.noise(30, 8, 0.78), 0.64, 0.66)
    g.set(Base_Color=g.mix(chip, g.mix(g.ramp(g.noise(5, 5), 0.3, 0.7), (0.36, 0.013, 0.010), (0.50, 0.022, 0.014)), (0.22, 0.21, 0.19)), Roughness=g.lerp(chip, 0.36, 0.7))
    dress("MAT_phone_red", 1.0, (0.30, 0.29, 0.27), 0.7, dust=0.5, scratch=0.4, radius=0.004, seed=51)
    enamel = plain("MAT_phone_plate", (0.72, 0.71, 0.66), 0.3)
    dress("MAT_phone_plate", 1.0, (0.09, 0.035, 0.015), 0.6, (0.12, 0.05, 0.02), radius=0.004, metal_edge=0.0, seed=52)
    ink = plain("MAT_phone_ink", (0.38, 0.014, 0.012), 0.5)
    for root, wall, n, right in (("Hall_EmergencyPhone", (1.9, -5.58, 0), (0, 1, 0), (-1, 0, 0)), ("Ops_WallPhone", (3.15, 4.9, 0), (-1, 0, 0), (0, -1, 0))):
        hs = O.get(root + "_Handset")
        ob = next((k for k in O[root].children_recursive if k.type == "MESH" and k is not hs), None)
        W = basis(wall, n, right)                                           # local: x right, y up, z out of the wall
        up = W.to_3x3() @ Vector((0, 1, 0))
        assert up.z > 0.9
        X = 0.03                                                            # body sits right of the handset
        P = lambda a, b, d: W @ Matrix.Translation((a, b, d))  # noqa: E731
        parts = [box("p", (X - 0.105, 1.15, 0.004), (X + 0.105, 1.53, 0.112), c, red, 0.012, W, 3),
                 box("p", (X - 0.092, 1.164, 0.108), (X + 0.092, 1.516, 0.121), c, red, 0.006, W, 3),
                 box("p", (X - 0.07, 1.404, 0.1205), (X + 0.07, 1.470, 0.1235), c, enamel, 0.0012, W),
                 text("p", "EMERGENCY", 0.034, c, ink, P(X, 1.4375, 0.1238))]
        for y in (1.20, 1.43):                                              # hinges on the right, latch on the left
            parts += [lathe("p", [(0.0, 0), (0.0075, 0.001), (0.0075, 0.049), (0.0, 0.05)], c, red, P(X + 0.103, y, 0.117) @ Matrix.Rotation(-math.pi / 2, 4, "X"), 16)]
        for sx in (-1, 1):
            for y in (1.180, 1.500):
                parts += [lathe("p", [(0.0075, 0), (0.0075, 0.002), (0.006, 0.0035), (0.0, 0.0038)], c, "MAT_stainless", P(X + sx * 0.078, y, 0.121), 18),
                          boxes("p", [((-0.006, -0.0007, 0.0034), (0.006, 0.0007, 0.0042))], c, "MAT_ink", 0, P(X + sx * 0.078, y, 0.121) @ Matrix.Rotation(sx * y * 9, 4, "Z"))]
            for y, s_ in ((1.545, 1), (1.135, -1)):
                parts += [box("p", (X + sx * 0.075 - 0.016, min(y, y - s_ * 0.03) - 0.0, 0.002), (X + sx * 0.075 + 0.016, max(y, y - s_ * 0.03) + 0.0, 0.008), c, red, 0.003, W),
                          lathe("p", [(0.0075, 0), (0.0075, 0.004), (0.0, 0.005)], c, "MAT_metal", P(X + sx * 0.075, y - s_ * 0.008, 0.008), 6, False)]
        parts += [boxes("p", [((X - 0.035 + i * 0.010 + (j % 2) * 0.005, 1.215 + j * 0.010, 0.1208), (X - 0.030 + i * 0.010 + (j % 2) * 0.005, 1.220 + j * 0.010, 0.1216)) for i in range(8) for j in range(7)], c, "MAT_ink", 0, W)]
        # cradle: a steel fork off the side of the box, under the ear cup
        hx = -0.115
        parts += [box("p", (X - 0.112, 1.392, 0.045), (X - 0.103, 1.452, 0.105), c, "MAT_stainless", 0.002, W)]
        for d in (-1, 1):
            parts += [tube("p", [W @ Vector(q) for q in ((X - 0.106, 1.415, 0.088), (hx + 0.026, 1.412, 0.108), (hx + d * 0.0225, 1.408, 0.118), (hx + d * 0.0225, 1.407, 0.150), (hx + d * 0.0225, 1.418, 0.162))], 0.0035, c, "MAT_stainless")]
        merge_into(ob, parts)
        # handset: one clean shell. Cups face the wall, the grip bows out
        b_ = []
        arc = [(hx, 1.317 + 0.145 * s_, 0.152 + 0.030 * (1 - abs(s_) ** 2.2)) for s_ in [i / 6 for i in range(-6, 7)]]
        b_.append(tube("p", [W @ Vector(q) for q in arc], 0.0155, c, red, res=8, radii=[1.25, 1.2, 1.05, 0.95, 0.9, 0.9, 0.9, 0.9, 0.9, 0.95, 1.05, 1.2, 1.25]))
        for s_ in (1, -1):
            m_ = P(hx, 1.317 + s_ * 0.138, 0.166) @ Matrix.Rotation(math.pi + s_ * 0.16, 4, "X")
            b_.append(lathe("p", [(0.0, -0.010), (0.016, -0.008), (0.027, 0.002), (0.0325, 0.018), (0.0345, 0.034), (0.0355, 0.036), (0.0355, 0.046), (0.033, 0.050), (0.026, 0.0515), (0.0, 0.0500)], c, red, m_, 40))
            b_.append(lathe("p", [(0.0352, 0.0335), (0.0362, 0.035), (0.0352, 0.0365)], c, "MAT_ink", m_, 40))
            b_.append(boxes("p", [((math.cos(a) * r_ - 0.0012, math.sin(a) * r_ - 0.0012, 0.0500), (math.cos(a) * r_ + 0.0012, math.sin(a) * r_ + 0.0012, 0.0522)) for r_, k in ((0.006, 6), (0.012, 10), (0.018, 15)) for a in [i * 2 * math.pi / k for i in range(k)]], c, "MAT_ink", 0, m_))
        b_.append(lathe("p", [(0.0085, 0.0), (0.0085, -0.006), (0.0068, -0.008), (0.0074, -0.012), (0.0062, -0.014), (0.0068, -0.018), (0.0056, -0.020), (0.0060, -0.026), (0.0, -0.028)], c, "MAT_metal_dark",
                        P(hx, 1.317 - 0.160, 0.150) @ Matrix.Rotation(-math.pi / 2, 4, "X"), 14))
        merge_into(hs, b_)
        cord = O.get(root + "_Cord")
        if cord:                                                             # start the cord exactly at the strain relief
            bpy.context.view_layer.update()
            loc = cord.matrix_world.inverted() @ (W @ Vector((hx, 1.132, 0.150)))
            bp = cord.data.splines[0].bezier_points
            d = loc - bp[0].co
            bp[0].co, bp[0].handle_left, bp[0].handle_right = loc, bp[0].handle_left + d, bp[0].handle_right + d
            end = cord.matrix_world.inverted() @ (W @ Vector((X - 0.03, 1.150, 0.06)))
            d = end - bp[2].co
            bp[2].co, bp[2].handle_left, bp[2].handle_right = end, bp[2].handle_left + d, bp[2].handle_right + d


# ---- vending machine ---------------------------------------------------------------------------------------------------
def vending():
    c = sub("VENDING")
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    wire = plain("MAT_coil", (0.62, 0.62, 0.60), 0.3, 1.0)
    lanes = [7.10, 7.25, 7.40, 7.55, 7.70]
    trays, z = [], 1.80
    while z > 0.40:                                                           # find the five trays by dropping rays behind the front row
        ok, p, n, *_ = SC.ray_cast(dg, Vector((7.325, -9.66, z)), Vector((0, 0, -1)), distance=1.2)
        if not ok:
            break
        if n.z > 0.5 and p.z > 0.36 and (not trays or trays[-1] - p.z > 0.1):
            trays.append(p.z)
        z = p.z - 0.03
    trays = trays[:5]
    print("VENDING trays", [round(t, 3) for t in trays])
    k = 0
    for ti, t in enumerate(trays):
        for li, x in enumerate(lanes):
            turns, r = 6, 0.046
            pts = [(x + r * math.sin(a), -9.445 - 0.30 * a / (2 * math.pi * turns), t + r + 0.004 - r * math.cos(a)) for a in [i * math.pi / 6 for i in range(12 * turns + 1)]]
            tube("Vend_Coil", pts, 0.0021, c, wire, res=2)                   # a full spiral: each packet stands between two turns
            for back in (0, 1):
                if (ti * 5 + li) % 7 == 3 and back:                          # one lane nearly sold out
                    continue
                k += 1
                snack_bag("Vend_Bag", (ti * 5 + li * 3 + ti) % 12, 0.112, 0.162, c, Matrix.Translation((x, -9.595 - back * 0.10, t + 0.088)) @ Matrix.Rotation(math.pi, 4, "Z")
                          @ Matrix.Rotation(math.pi / 2 - random.uniform(0.02, 0.12), 4, "X"))
    if trays:
        lamp("AREA", "Light_Vending", (7.4, -9.47, 1.80), 6, (0.90, 0.97, 1.0), (7.4, -9.55, 1.0), size=0.7, size_y=0.04)
    # price tags that can be read, and button cards that show a can: the model's own were smears
    for ti, t in enumerate(trays):
        for li, x in enumerate(lanes):
            mw = basis((x + 0.004, -9.3955, t - 0.022), (0, 1, 0), (-1, 0, 0))
            boxes("Vend_Tag", [((-0.026, -0.0115, -0.004), (0.026, 0.0115, 0.0012))], c, "MAT_paint_white", 0.0008, mw)
            text("Vend_TagText", f"{'ABCDE'[ti]}{5 - li}  {0.8 + 0.1 * ((ti * 3 + li) % 8):.2f}", 0.0125, c, "MAT_ink", mw @ Matrix.Translation((0, 0, 0.0014)), 0.0)
    cam = O["CAM_Break_Vending"]
    f_ = cam.data.lens / cam.data.sensor_width
    org, rot = cam.matrix_world.translation, cam.matrix_world.to_3x3()
    ray = lambda u, v: SC.ray_cast(dg, org, rot @ Vector(((u - 640) / 1280 / f_, (360 - v) / 1280 / f_, -1)).normalized(), distance=6)  # noqa: E731
    cards = []
    for n, v in enumerate((332.5, 375.5, 418.5, 462, 504.5)):
        hits = [ray(u, v + dv) for u, dv in ((641, -15), (675, -15), (675, 15), (641, 15))]
        if not all(h[0] for h in hits):
            continue
        P = [h[1] for h in hits]
        grid = [ray(641 + 34 * i / 8, v - 15 + 30 * j / 8) for i in range(9) for j in range(9)]
        y = max(g_[1].y for g_ in grid if g_[0]) + 0.0015
        x0, x1, z0, z1 = min(p.x for p in P), max(p.x for p in P), min(p.z for p in P), max(p.z for p in P)
        paper(f"Vend_Button_{n}", f"drink_{n}", x1 - x0 + 0.006, z1 - z0 + 0.006, basis(((x0 + x1) / 2, y, (z0 + z1) / 2), (0, 1, 0), (-1, 0, 0)), c, curl=0.0)
        cards.append((Vector(((x0 + x1) / 2, y, (z0 + z1) / 2)), x1 - x0 + 0.006, z1 - z0 + 0.006))
    if len(cards) == 5:                                                       # the sixth is behind a chair from that camera
        p = cards[4][0] + (cards[4][0] - cards[0][0]) / 4
        paper("Vend_Button_5", "drink_5", cards[4][1], cards[4][2], basis(p, (0, 1, 0), (-1, 0, 0)), c, curl=0.0)
    # a door pane: the goods were standing in open air
    me = bpy.data.meshes.new("Vend_Glass")
    me.from_pydata([(7.775, -9.378, 0.46), (7.025, -9.378, 0.46), (7.025, -9.378, 1.795), (7.775, -9.378, 1.795)], [], [(0, 1, 2, 3)])
    gl = MATS.new("MAT_vend_glass")
    gl.use_nodes = True
    gl.node_tree.nodes.clear()
    g = G(gl)
    tr, gs, mx, fr, out = g.n("BsdfTransparent"), g.n("BsdfAnisotropic"), g.n("MixShader"), g.n("Fresnel"), g.n("OutputMaterial")
    gs.inputs["Roughness"].default_value = 0.05
    fr.inputs["IOR"].default_value = 1.45
    smear = g.ramp(g.noise(7, 6, 0.7), 0.55, 0.8, 0.0, 0.035)
    g.put(mx.inputs[0], g.m("ADD", g.mul(fr.outputs[0], 0.9), smear))
    g.put(mx.inputs[1], tr.outputs[0])
    g.put(mx.inputs[2], gs.outputs[0])
    g.put(out.inputs[0], mx.outputs[0])
    link("Vend_Glass", me, c, gl)


# ---- kitchen -----------------------------------------------------------------------------------------------------------
def kitchen():
    c = sub("KITCHEN")
    for pat in (r"^Break_DoorRail", r"^Break_CabDoorLine", r"^Break_UpperDoorLine", r"^Break_CabHandle", r"^Break_UpperHandle", r"^Break_SinkRim", r"^Break_SinkWall", r"^Break_SinkFloor", r"^Break_SinkDrain"):
        drop(pat)
    dress("MAT_laminate_dark", 0.6, (0.20, 0.10, 0.045), 0.6, (0.02, 0.012, 0.006), seed=61, metal_edge=0.0, radius=0.003, scratch=0.3)
    src = MATS["MAT_laminate_dark"]
    rnd = random.Random(5)

    def wood(k):
        m = src.copy()
        m.name = f"MAT_cabinet_{k}"
        mp = next(n for n in m.node_tree.nodes if n.type == "MAPPING" and n.outputs[0].links and n.outputs[0].links[0].to_node.type == "TEX_IMAGE")
        mp.inputs["Location"].default_value = (rnd.uniform(0, 9), rnd.uniform(0, 9), rnd.uniform(0, 9))
        mx = next((n for n in m.node_tree.nodes if n.type == "MIX" and n.blend_type == "MULTIPLY" and not n.inputs[7].is_linked), None)
        if mx:
            t, v = mx.inputs[7].default_value[:3], rnd.uniform(0.78, 1.18)
            mx.inputs[7].default_value = (t[0] * v, t[1] * v * rnd.uniform(0.94, 1.05), t[2] * v * rnd.uniform(0.9, 1.05), 1)
        return m

    def door(name, w, h, mat, mw, rail=0.055):
        a, b = w / 2, h / 2
        boxes(name, [((-a, -b, 0), (-a + rail, b, 0.019)), ((a - rail, -b, 0), (a, b, 0.019)), ((-a + rail, -b, 0), (a - rail, -b + rail, 0.019)), ((-a + rail, b - rail, 0), (a - rail, b, 0.019))], c, mat, 0.0022, mw)
        boxes(name + "_Panel", [((-a + rail - 0.002, -b + rail - 0.002, 0), (a - rail + 0.002, b - rail + 0.002, 0.009))], c, mat, 0, mw)

    def bow(mw, x, y, vertical=True, length=0.115):
        e = length / 2
        q = [(0, -e, 0), (0, -e, 0.020), (0, -e * 0.8, 0.029), (0, e * 0.8, 0.029), (0, e, 0.020), (0, e, 0)]
        tube("Break_Handle", [mw @ Vector((x + (0 if vertical else p[1]), y + (p[1] if vertical else 0), 0.018 + p[2])) for p in q], 0.0048, c, "MAT_stainless")

    ys = [-9.90, -9.18, -8.46, -7.74, -7.02]
    right = (0, -1, 0)
    for k in range(4):
        y0, y1 = ys[k], ys[k + 1]
        mid, w = (y0 + y1) / 2, y1 - y0 - 0.005
        # wall units: one hangs a touch low, one was never shut
        tilt = {1: 0.006}.get(k, 0.0)
        mw = basis((10.8495, mid, 1.80 - tilt), (-1, 0, 0), right) @ Matrix.Rotation({1: 0.004, 3: -0.003}.get(k, 0), 4, "Z")
        if k == 2:
            hinge = Matrix.Translation((w / 2, 0, 0))
            mw = mw @ hinge @ Matrix.Rotation(math.radians(5), 4, "Y") @ hinge.inverted()
        door(f"Break_WallDoor_{k}", w, 0.672, wood(f"wall_{k}"), mw)
        side = -1 if k % 2 else 1
        if k == 3:                                                          # the handle somebody replaced with what was in the drawer
            lathe("Break_Knob", [(0.006, 0.018), (0.006, 0.030), (0.015, 0.036), (0.016, 0.043), (0.010, 0.049), (0.0, 0.050)], c, "MAT_brass", mw @ Matrix.Translation((-w / 2 + 0.030, -0.26, 0)))
        else:
            bow(mw, side * (w / 2 - 0.028), -0.235)
        # base units; the one under the microwave is drawers
        if k == 0:
            hs = [(0.10, 0.345), (0.35, 0.595), (0.60, 0.845)]
            for j, (z0, z1) in enumerate(hs):
                out = 0.012 if j == 1 else 0.0                              # a drawer that does not quite close
                mw = basis((10.5995 - out, mid, (z0 + z1) / 2), (-1, 0, 0), right)
                door(f"Break_Drawer_{j}", w, z1 - z0, wood(f"drawer_{j}"), mw, 0.04)
                bow(mw, 0, 0.0, False, 0.13)
        else:
            mw = basis((10.5995, mid, 0.4725), (-1, 0, 0), right) @ Matrix.Rotation({2: 0.003}.get(k, 0), 4, "Z")
            door(f"Break_BaseDoor_{k}", w, 0.745, wood(f"base_{k}"), mw)
            bow(mw, (1 if k % 2 else -1) * (w / 2 - 0.028), 0.29)

    # sink: a pressed bowl with round corners, a lip, a strainer, and the washing-up
    bm = bmesh.new()
    cx, cy = 10.875, -7.85
    rings = [superring(bm, cx, cy, *r) for r in ((0.198, 0.272, 7, 0.9005), (0.196, 0.270, 7, 0.9045), (0.188, 0.262, 7, 0.9062), (0.168, 0.243, 6, 0.9058), (0.160, 0.235, 6, 0.9010), (0.157, 0.232, 6, 0.890), (0.150, 0.225, 5.5, 0.790),
                                                 (0.144, 0.219, 5, 0.765), (0.130, 0.205, 4.5, 0.752), (0.105, 0.180, 4, 0.7475), (0.045, 0.045, 2, 0.7440), (0.041, 0.041, 2, 0.7400), (0.0395, 0.0395, 2, 0.7330))]
    for a, b in zip(rings, rings[1:]):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("Break_SinkBowl")
    bm.to_mesh(me)
    bm.free()
    if me.polygons[0].normal.z < -0.5:
        me.flip_normals()
    g = G(plain("MAT_sink_steel", (0.5, 0.5, 0.5), 0.3, 1.0))
    br = g.noise(1.0, 3, 0.6, stretch=(6, 260, 260))
    scr = g.mul(g.m("MAXIMUM", g.ramp(g.noise(1, 2, 0.5, stretch=(5, 240, 5)), 0.68, 0.73), g.ramp(g.noise(1, 2, 0.5, stretch=(210, 5, 5)), 0.69, 0.74)), 1.0)
    tide = g.mul(g.ramp(g.noise(16, 5, 0.6), 0.46, 0.56), g.ramp(g.sep(g.pos)[2], 0.80, 0.745))
    g.set(Base_Color=g.mix(g.mul(tide, 0.5), g.mix(scr, (0.40, 0.41, 0.41), (0.62, 0.62, 0.62)), (0.36, 0.33, 0.27)), Roughness=g.m("ADD", g.ramp(br, 0.3, 0.7, 0.24, 0.36), g.mul(tide, 0.25)), Normal=g.bump(br, 0.05, 0.001))
    link("Break_SinkBowl", me, c, g.mat, smooth=True)
    lathe("Break_SinkStrainer", [(0.0, 0.003), (0.028, 0.0025), (0.034, 0.004), (0.038, 0.002)], c, "MAT_stainless", Matrix.Translation((cx, cy, 0.7405)), 36)
    boxes("Break_SinkHoles", [((math.cos(a) * r - 0.002, math.sin(a) * r - 0.002, 0.0027), (math.cos(a) * r + 0.002, math.sin(a) * r + 0.002, 0.0038)) for r, n in ((0.008, 5), (0.016, 10), (0.024, 14)) for a in [i * 2 * math.pi / n for i in range(n)]],
          c, "MAT_ink", 0, Matrix.Translation((cx, cy, 0.7405)))
    china = plain("MAT_plate", (0.66, 0.66, 0.62), 0.12, Coat_Weight=0.5)
    for k, (dx, dy, tilt, r) in enumerate(((0.02, 0.11, 0.62, 0.092), (0.035, 0.125, 0.70, 0.085))):
        pm = Matrix.Translation((cx + dx, cy + dy, 0.806 + 0.012 * k)) @ Matrix.Rotation(tilt, 4, "X") @ Matrix.Rotation(0.2, 4, "Y")
        lathe("Break_Plate", [(0.0, 0.0), (r * 0.55, 0.0), (r * 0.62, 0.002), (r, 0.012), (r, 0.014), (r * 0.60, 0.005), (0.0, 0.004)], c, china, pm, 44)
    tube("Break_Fork", [(cx - 0.09, cy - 0.05, 0.7525), (cx - 0.04, cy - 0.11, 0.752), (cx + 0.02, cy - 0.15, 0.757)], 0.0026, c, "MAT_stainless")
    sp = plain("MAT_sponge", (0.62, 0.43, 0.05), 0.95)
    g = G(sp)
    g.set(Normal=g.bump(g.ramp(g.voro(420), 0.1, 0.45), 0.9, 0.002), Base_Color=g.mix(g.ramp(g.sep(g.pos)[2], 0.928, 0.930), (0.60, 0.42, 0.06), (0.03, 0.15, 0.06)))
    box("Break_Sponge", (-0.045, -0.03, 0), (0.045, 0.03, 0.030), c, sp, 0.005, Matrix.Translation((10.655, -8.02, 0.9005)) @ Matrix.Rotation(0.5, 4, "Z"))
    # table and newspaper
    n_ = O["Break_Newspaper"]
    lo, hi = wbb(n_)
    paper("Break_NewsFront", "newspaper", hi.x - lo.x, hi.y - lo.y, Matrix.Translation(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z)) @ Matrix.Rotation(math.pi, 4, "Z"), c, curl=0.012, seed=2)
    lo, hi = wbb(O["Break_ChipBagOnTable"])
    O.remove(O["Break_ChipBagOnTable"])
    snack_bag("Break_OpenBag", 0, 0.15, 0.21, c, Matrix.Translation(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z + 0.026)) @ Matrix.Rotation(2.6, 4, "Z"), 0.024)


# ---- shelves in Dr. Smith's office ---------------------------------------------------------------------------------------
def smith():
    c = sub("OFFICE")
    mat = G("MAT_spines_worn")
    uvn = mat.n("UVMap")
    t = mat.image(TEX / "spines2.jpg", uvn.outputs[0])
    mat.set(Base_Color=t.outputs["Color"], Roughness=0.62, Normal=mat.bump(mat.m("SINE", mat.mul(mat.sep(mat.pos)[2], 5200.0)), 0.10, 0.0003))
    rnd = random.Random(8)
    for nm, first, count in (("Smith_Bookshelf_Books", 0, 140), ("Smith_Cabinet_Books", 140, 100)):
        o = O[nm]
        me = o.data
        uv = me.uv_layers.active.data
        cells = list(range(first, first + count))
        rnd.shuffle(cells)
        k, i, polys = 0, 0, me.polygons
        while i < len(polys):                                                # 12 board faces, then one flat spine or five strips
            spine = polys[i + 12] if i + 12 < len(polys) else None
            if spine is None:
                break
            us = [uv[l_].uv.x for l_ in spine.loop_indices]
            n = 13 if max(us) - min(us) > 0.1 else 17
            us = [uv[l_].uv for p in polys[i:i + n] for l_ in p.loop_indices]
            col, row = int(min(u.x for u in us) * 8 + 1e-3), int((1 - max(u.y for u in us)) * 6 + 1e-3)
            cell = cells[k % len(cells)]
            for p in polys[i:i + n]:
                for l_ in p.loop_indices:
                    q = uv[l_].uv
                    fx, fy = q.x * 8 - col, (1 - q.y) * 6 - row
                    uv[l_].uv = ((cell % 20 + min(1, max(0, fx))) / 20, 1 - (cell // 20 + min(1, max(0, fy))) / 12)
            k, i = k + 1, i + n
        print("SHELF", nm, k, "volumes")
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.00005)
        bm.to_mesh(me)
        bm.free()
        me.shade_smooth()
        o.modifiers.new("ES", "EDGE_SPLIT").split_angle = math.radians(34)
        me.materials.clear()
        me.materials.append(mat.mat)
    g = G(MATS["MAT_pages"])                                                  # page blocks: leaves, foxing, dust on top
    x, y, z = g.sep(g.pos)
    g.set(Base_Color=g.mix(g.ramp(g.noise(9, 5), 0.35, 0.7), (0.60, 0.53, 0.39), (0.40, 0.31, 0.19)), Normal=g.bump(g.noise(1.0, 2, 0.6, stretch=(1800, 1800, 1800)), 0.4, 0.0006))
    dress("MAT_pages", 0, dirt=0.5, dust=0.6, grime=(0.1, 0.08, 0.05), seed=71)

    # the white block on the bookshelf was her lab coat, hung on a stand that stood inside the shelf
    drop(r"^Smith_(CoatHook|CoatStand|LabCoat)")
    cx, cy = 13.15, -0.04
    iron = "MAT_metal_dark"
    tube("Smith_CoatStand", [(cx, cy, 0.02), (cx, cy, 1.80)], 0.014, c, iron, smooth=False)
    lathe("Smith_CoatStandBase", [(0.17, 0.0), (0.17, 0.010), (0.15, 0.018), (0.03, 0.026), (0.02, 0.05), (0.0, 0.05)], c, iron, Matrix.Translation((cx, cy, 0.0)), 40)
    for k in range(4):
        a = k * math.pi / 2 + 0.5
        d = Vector((math.cos(a), math.sin(a), 0))
        tube("Smith_CoatHook", [Vector((cx, cy, 1.73)), Vector((cx, cy, 1.71)) + d * 0.05, Vector((cx, cy, 1.73)) + d * 0.10, Vector((cx, cy, 1.80)) + d * 0.115], 0.006, c, iron)
    cloth = plain("MAT_coat_cotton", (0.60, 0.60, 0.57), 0.92, Sheen_Weight=0.2)
    g = G(cloth)
    x, y, z = g.sep(g.pos)
    g.set(Normal=g.bump(g.mul(g.m("SINE", g.mul(g.m("ADD", x, y), 4200.0)), g.m("SINE", g.mul(z, 4200.0))), 0.25, 0.0004),
          Base_Color=g.mix(g.ramp(g.noise(5, 6), 0.4, 0.75), (0.50, 0.50, 0.48), (0.36, 0.35, 0.31)))
    a = 0.5 + math.pi                                                          # hangs from the hook on the room side
    hook = Vector((cx + math.cos(a) * 0.105, cy + math.sin(a) * 0.105, 1.765))
    nu, nv = 72, 46
    vs, fs = [], []
    for j in range(nv + 1):
        t_ = j / nv
        zz = hook.z - 0.012 - 1.02 * t_
        w = 0.022 + 0.118 * min(1, t_ / 0.34) ** 0.8 + 0.050 * t_
        dp = 0.018 + 0.058 * min(1, t_ / 0.30) ** 0.8 + 0.022 * t_
        for i in range(nu):
            q = 2 * math.pi * i / nu
            f = (0.17 * math.sin(q * 6 + 0.8 + t_ * 0.9) + 0.11 * math.sin(q * 11 + 2 + t_ * 1.4) + 0.07 * math.sin(q * 3)) * min(1, 0.35 + t_ * 2)
            rr = 1 + f
            slit = -0.10 * math.exp(-((q - 4.0) / 0.10) ** 2) * min(1, t_ * 4)          # the open front
            lx, ly = math.cos(q) * w * (rr + slit), math.sin(q) * dp * (rr + slit)
            vs.append((hook.x + lx * math.sin(a) + ly * math.cos(a), hook.y - lx * math.cos(a) + ly * math.sin(a), zz - 0.012 * math.sin(q * 2 + 1) * t_))
    for j in range(nv):
        for i in range(nu):
            k = (i + 1) % nu
            fs.append((j * nu + i, j * nu + k, (j + 1) * nu + k, (j + 1) * nu + i))
    me = bpy.data.meshes.new("Smith_LabCoat")
    me.from_pydata(vs, [], fs)
    o = link("Smith_LabCoat", me, c, cloth, smooth=True)
    o.modifiers.new("T", "SOLIDIFY").thickness = 0.003
    for sg in (-1, 1):                                                          # sleeves hang down the sides, cuffs flat
        sx = Vector((math.sin(a), -math.cos(a), 0)) * sg
        pts = [hook + sx * r + Vector((0, 0, -zd)) + Vector((math.cos(a), math.sin(a), 0)) * ff for r, zd, ff in ((0.05, 0.10, 0.02), (0.115, 0.20, 0.035), (0.150, 0.36, 0.055), (0.160, 0.52, 0.062), (0.158, 0.68, 0.072), (0.154, 0.76, 0.078))]
        tube(f"Smith_Sleeve_{sg}", pts, 0.043, c, cloth, res=10, radii=[0.8, 1.1, 1.0, 0.92, 0.86, 0.84])
    box("Smith_CoatPocket", (-0.055, -0.065, 0), (0.055, 0.065, 0.004), c, cloth, 0.0015, basis(hook + Vector((math.cos(a), math.sin(a), 0)) * 0.094 + Vector((math.sin(a), -math.cos(a), 0)) * 0.085 + Vector((0, 0, -0.60)), (math.cos(a), math.sin(a), 0.06), (math.sin(a), -math.cos(a), 0)))

    # the photograph on her desk, turned so the visitor can just see it
    fm = basis((11.53, -0.13, 0.7905), (-0.52, -0.85, 0.0), (0.85, -0.52, 0.0))
    up_ = (fm.to_3x3() @ Vector((0, 1, 0))).z
    if up_ < 0:
        fm = basis((11.53, -0.13, 0.7905), (-0.52, -0.85, 0.0), (-0.85, 0.52, 0.0))
    W = fm @ Matrix.Rotation(math.radians(-13), 4, "X")
    w, h = 0.205, 0.155
    wood_ = plain("MAT_photo_frame", (0.045, 0.020, 0.010), 0.35, Coat_Weight=0.4)
    dress("MAT_photo_frame", 0.8, (0.16, 0.08, 0.035), 0.3, dust=0.5, metal_edge=0.0, radius=0.002, seed=72)
    boxes("Smith_PhotoFrame", [((-w / 2, 0, -0.008), (w / 2, 0.017, 0.006)), ((-w / 2, h - 0.017, -0.008), (w / 2, h, 0.006)), ((-w / 2, 0.017, -0.008), (-w / 2 + 0.017, h - 0.017, 0.006)), ((w / 2 - 0.017, 0.017, -0.008), (w / 2, h - 0.017, 0.006))],
          c, wood_, 0.002, W)
    ph = paper("Smith_Photo", "photo_smith", w - 0.03, h - 0.03, W @ Matrix.Translation((0, h / 2, -0.003)), c, curl=0.0)
    G(ph.data.materials[0]).set(Roughness=0.12, Coat_Weight=0.5)
    boxes("Smith_PhotoStrut", [((-0.022, 0.004, -0.0095), (0.022, 0.12, -0.0075))], c, "MAT_ink", 0, fm @ Matrix.Translation((0, 0, -0.052)) @ Matrix.Rotation(math.radians(12), 4, "X"))
    boxes("Smith_PhotoBack", [((-w / 2 + 0.004, 0.004, -0.0095), (w / 2 - 0.004, h - 0.004, -0.0078))], c, "MAT_ink", 0, W)
    # small things she uses
    pen("Smith_FountainPen", c, Matrix.Translation((11.05, -0.60, 0.7955)) @ Matrix.Rotation(1.1, 4, "Z") @ Matrix.Rotation(math.pi / 2, 4, "X"), (0.09, 0.012, 0.012))
    sticky(5, c, Matrix.Translation((10.86, -0.34, 0.7925)) @ Matrix.Rotation(0.25, 4, "Z"))
    terminal("classic_laptop_screen.001", "term_smith", "x")


def terminal(obj, stem, axis):
    """give a laptop a working screen: the lit face of its lid shows a page"""
    o = O[obj]
    me = o.data
    idx = next((i for i, s in enumerate(o.material_slots) if s.material and "screen" in s.material.name), None)
    pts = [o.matrix_world @ me.vertices[v].co for p in me.polygons if p.material_index == idx for v in p.vertices]
    if not pts:
        print("NO SCREEN FACES", obj)
        return
    k = 0 if axis == "x" else 1
    a0, a1, z0, z1 = min(p[k] for p in pts), max(p[k] for p in pts), min(p.z for p in pts), max(p.z for p in pts)
    g = G("MAT_" + stem)
    q = g.sep(g.pos)
    u = g.m("DIVIDE", g.m("SUBTRACT", q[k], a0), a1 - a0)
    if axis == "x":
        u = g.m("SUBTRACT", 1.0, u)                                              # read from the +y side
    cmb = g.n("CombineXYZ")
    g.put(cmb.inputs[0], u)
    g.put(cmb.inputs[1], g.m("DIVIDE", g.m("SUBTRACT", q[2], z0), z1 - z0))
    t = g.image(TEX / f"{stem}.jpg", cmb.outputs[0])
    g.set(Base_Color=(0.01, 0.01, 0.01), Roughness=0.18, Emission_Color=t.outputs["Color"], Emission_Strength=0.9)
    o.material_slots[idx].material = g.mat
    print("TERMINAL", obj, round(a1 - a0, 3), round(z1 - z0, 3))


# ---- notice boards ----------------------------------------------------------------------------------------------------------
def pushpin(c, mw, k):
    m = plain(f"MAT_pin_{k % 5}", [(0.45, 0.02, 0.02), (0.02, 0.07, 0.35), (0.5, 0.33, 0.02), (0.55, 0.55, 0.52), (0.02, 0.22, 0.07)][k % 5], 0.25)
    lathe("Pushpin", [(0.0048, 0.0), (0.0050, 0.0015), (0.0028, 0.0030), (0.0024, 0.0080), (0.0046, 0.0100), (0.0046, 0.0114), (0.0, 0.0118)], c, m, mw, 16)


def notices():
    c = sub("NOTICES")
    drop(r"^Notice_Pin")
    rnd = random.Random(12)
    k = 0
    for o in sorted([o for o in O if re.match(r"^Notice(\.\d+)?$", o.name) and o.type == "MESH"], key=lambda o: o.name):
        stem = o.data.materials[0].name.replace("MAT_gfx_", "")
        M = o.matrix_world.copy()
        w, h = o.dimensions.x, o.dimensions.z
        w, h = 0.205, 0.29
        B_ = M @ Matrix(((-1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))        # sheet x, y, z -> notice -x, z, y
        B_ = B_ @ Matrix.Translation((rnd.uniform(-0.022, 0.022), rnd.uniform(-0.018, 0.018), 0.0006 * (k % 3))) @ Matrix.Rotation(rnd.uniform(-0.06, 0.06) if k % 5 != 3 else 0.10, 4, "Z")
        paper(f"Notice_Sheet_{k}", stem, w, h, B_, c, curl=rnd.uniform(0.008, 0.022), seed=k)
        for px in ((0.0,) if k % 3 else (-0.42, 0.42)):
            pushpin(c, B_ @ Matrix.Translation((px * w + rnd.uniform(-0.01, 0.01), h / 2 - 0.013, 0.0012)), rnd.randrange(5))
        O.remove(o)
        k += 1
    # odds and ends between the sheets
    for j, (x, y, z, n, r) in enumerate(((6.2245, -8.16, 1.42, (1, 0, 0), (0, 1, 0)), (6.2245, -7.74, 1.64, (1, 0, 0), (0, 1, 0)))):
        sticky(4 if j == 0 else 0, c, basis((x, y, z), n, r) @ Matrix.Rotation(0.08 - j * 0.2, 4, "Z"))
    for j, (x, z) in enumerate(((9.95, 1.62), (9.94, 1.50))):
        mw = basis((x, -5.559, z), (0, 1, 0), (-1, 0, 0)) @ Matrix.Rotation(0.1 * j, 4, "Z")
        paper(f"Board_Card_{j}", "sticky_3" if j else "sticky_0", 0.06, 0.06, mw, c, 0.008, j)
        pushpin(c, mw @ Matrix.Translation((0, 0.022, 0.001)), j + 1)
    print("NOTICES", k)


# ---- security booth ----------------------------------------------------------------------------------------------------------
def wall_panels(name, c, mat, mw, w, h, pitch=0.60, gap=0.006, t=0.010):
    """powder-coated steel lining in separate sheets, screwed at the corners. mw: x along the wall, y up, z out"""
    n = max(1, round(w / pitch))
    p = w / n
    boxes(name, [((i * p + gap / 2, 0, 0), ((i + 1) * p - gap / 2, h, t)) for i in range(n)], c, mat, 0.0015, mw)
    for i in range(n):
        for x in (i * p + 0.035, (i + 1) * p - 0.035):
            for y in (0.035, h - 0.035) + ((h / 2,) if h > 0.9 else ()):
                lathe(name + "_Screw", [(0.0052, 0.0), (0.0048, 0.0016), (0.0, 0.0022)], c, "MAT_stainless", mw @ Matrix.Translation((x, y, t)), 10)


def trunking(name, c, a, b, n, w=0.05, d=0.028):
    """grey PVC cable trunking with its lid line and joint covers"""
    trunk = plain("MAT_trunking", (0.115, 0.120, 0.122), 0.5)
    a, b = Vector(a), Vector(b)
    mw = basis(a, n, b - a)
    L_ = (b - a).length
    boxes(name, [((0, -w / 2, 0), (L_, w / 2, d * 0.8)), ((0, -w / 2 + 0.003, d * 0.8), (L_, w / 2 - 0.003, d))], c, trunk, 0.001, mw)
    for x in [x for x in (0.9, 1.9, 2.9, 3.9) if x < L_ - 0.1]:
        boxes(name + "_Joint", [((x - 0.02, -w / 2 - 0.002, 0), (x + 0.02, w / 2 + 0.002, d + 0.002))], c, trunk, 0.001, mw)


def key_hook(c, loc, k, n=(1, 0, 0)):
    """a hook with a real key: ring, bow, blade with cuts, coloured tag"""
    mw = basis(loc, n, (0, 1, 0))
    tube("Key_Hook", [mw @ Vector(p) for p in ((0, 0, 0), (0, 0, 0.014), (0, 0.003, 0.019), (0, 0.008, 0.020))], 0.0013, c, "MAT_stainless")
    sw = 0.05 * math.sin(k * 2.7)
    K = mw @ Matrix.Translation((0, 0.003, 0.011)) @ Matrix.Rotation(sw, 4, "Z")
    tube("Key_Ring", [K @ Vector((0.010 * math.sin(a), -0.010 + 0.010 * math.cos(a), 0)) for a in [i * math.pi / 5 for i in range(10)]], 0.0007, c, "MAT_stainless", cyclic=True)
    brass = "MAT_brass" if k % 3 else "MAT_stainless"
    boxes("Key", [((-0.010, -0.040, -0.001), (0.010, -0.018, 0.001)), ((-0.0035, -0.072, -0.001), (0.0035, -0.040, 0.001))] + [((0.0035, -0.070 + i * 0.006, -0.001), (0.0035 + 0.0012 + 0.0010 * ((i * k + i) % 3), -0.0665 + i * 0.006, 0.001)) for i in range(4)],
          c, brass, 0.0004, K)
    tag = plain(f"MAT_keytag_{k % 4}", [(0.40, 0.03, 0.02), (0.04, 0.12, 0.35), (0.45, 0.32, 0.03), (0.05, 0.22, 0.08)][k % 4], 0.45)
    T = K @ Matrix.Translation((0.004, -0.018, 0.0024)) @ Matrix.Rotation(0.25, 4, "Z")
    boxes("Key_Tag", [((-0.009, -0.044, -0.0008), (0.009, 0.0, 0.0008))], c, tag, 0.0005, T)
    boxes("Key_TagLabel", [((-0.0065, -0.034, 0.0008), (0.0065, -0.012, 0.0011))], c, "MAT_paint_white", 0, T)
    text("Key_TagNo", str(401 + k * 3), 0.009, c, "MAT_ink", T @ Matrix.Translation((0, -0.023, 0.0013)), 0.0)


def booth():
    c = sub("BOOTH")
    lining = plain("MAT_booth_lining", (0.135, 0.165, 0.155), 0.45)
    dress("MAT_booth_lining", 0.9, (0.28, 0.28, 0.27), 0.8, scratch=0.5, seed=81, radius=0.003)
    wall_panels("Sec_Lining_W", c, lining, basis((3.5405, -2.995, 1.20), (1, 0, 0), (0, 1, 0)), 2.09, 1.28)
    wall_panels("Sec_Lining_E", c, lining, basis((5.7495, -0.905, 0.06), (-1, 0, 0), (0, -1, 0)), 2.09, 2.40)
    boxes("Sec_Rail_W", [((3.54, -2.99, 1.165), (3.562, -0.905, 1.197)), ((3.54, -2.99, 2.483), (3.562, -0.905, 2.515))], c, "MAT_metal_dark", 0.003)
    trunking("Sec_Trunk_Drop", c, (3.5505, -2.90, 0.945), (3.5505, -2.90, 2.48), (1, 0, 0))
    trunking("Sec_Trunk_Top", c, (3.60, -2.999, 2.36), (5.70, -2.999, 2.36), (0, 1, 0))
    for x in (4.35, 5.05):
        tube("Sec_MonitorLead", [(x - 0.35, -2.80, 1.16), (x - 0.30, -2.90, 1.06), (x - 0.18, -2.94, 0.950), (x - 0.02, -2.955, 0.947), (x + 0.1, -2.95, 0.946)], 0.0035, c, "MAT_ink")
    # keys
    drop(r"^Sec_Key(\.\d+)?$")
    k = 0
    for z in (1.685, 1.545, 1.405):
        for j in range(5):
            if (z, j) == (1.545, 3):
                boxes("Sec_KeyOut", [((3.6105, -2.055 + 0.0, 1.492), (3.6115, -2.022, 1.530))], c, "MAT_switch_red")
            key_hook(c, (3.610, -2.135 + j * 0.0925, z), k) if (z, j) != (1.545, 3) else tube("Key_HookEmpty", [(3.61, -2.135 + j * 0.0925, z), (3.624, -2.135 + j * 0.0925, z), (3.630, -2.135 + j * 0.0925, z + 0.008)], 0.0013, c, "MAT_stainless")
            k += 1
    # counter front: doors, drawers, vents, kick plate
    y = -2.4495
    fronts, grips = [], []
    for j, (x0, x1) in enumerate(((3.62, 4.12), (4.13, 4.63), (4.64, 5.14), (5.15, 5.67))):
        rows = [(0.12, 0.36), (0.37, 0.61), (0.62, 0.86)] if j == 2 else [(0.12, 0.86)]
        for z0, z1 in rows:
            fronts.append(((x0, y, z0), (x1, y + 0.016, z1)))
            if j == 2:
                grips.append(((x0 + 0.17, y + 0.016, z1 - 0.060), (x1 - 0.17, y + 0.030, z1 - 0.045)))
            else:
                hx = x1 - 0.05 if j % 2 == 0 else x0 + 0.04
                grips.append(((hx, y + 0.016, 0.60), (hx + 0.012, y + 0.034, 0.76)))
    boxes("Sec_CounterFronts", fronts, c, "MAT_door", 0.002)
    boxes("Sec_CounterGrips", grips, c, "MAT_stainless", 0.003)
    boxes("Sec_CounterVents", [((4.20 + i * 0.03, y + 0.0155, 0.16), (4.214 + i * 0.03, y + 0.0168, 0.28)) for i in range(12)], c, "MAT_ink")
    # on the desk
    gooseneck("Booth_Lamp", c, (4.70, -2.885, 0.94), (4.90, -2.72, 1.27), 24)
    paper("Sec_LogPage", "logsheet", 0.21, 0.222, Matrix.Translation((4.90, -2.735, 0.9605)) @ Matrix.Rotation(math.pi + 0.03, 4, "Z"), c, curl=0.005, seed=4)
    pen("Booth_Pen", c, Matrix.Translation((5.015, -2.70, 0.968)) @ Matrix.Rotation(2.4, 4, "Z") @ Matrix.Rotation(math.pi / 2, 4, "X"))
    for x, z, w_, h_, m_ in ((4.49, 1.118, 0.13, 0.026, "MAT_indicator_off"),):
        boxes("Sec_RadioLCD", [((x - w_ / 2, -2.650, z), (x + w_ / 2, -2.6485, z + h_))], c, plain("MAT_radio_lcd", (0.02, 0.05, 0.02), 0.2, emit=(0.35, 0.9, 0.4), power=0.9))
    boxes("Sec_RadioGrille", [((4.415, -2.650, 0.965 + i * 0.011), (4.515, -2.6480, 0.970 + i * 0.011)) for i in range(11)], c, "MAT_ink")
    for i, z in enumerate((0.985, 1.030, 1.075)):
        lathe("Sec_RadioKnob", [(0.011, 0), (0.010, 0.010), (0.0, 0.011)], c, "MAT_stainless" if i else "MAT_switch_red", basis((4.548, -2.650, z), (0, 1, 0)), 20)
    tube("Sec_RadioMicLead", [(4.42, -2.645, 0.96), (4.40, -2.60, 0.946), (4.43, -2.54, 0.945), (4.38, -2.52, 0.945), (4.41, -2.48, 0.948), (4.46, -2.485, 0.952)], 0.0028, c, "MAT_ink", res=10)
    box("Sec_RadioMic", (-0.026, -0.038, 0), (0.026, 0.038, 0.028), c, "MAT_rec_black", 0.007, Matrix.Translation((4.49, -2.49, 0.9405)) @ Matrix.Rotation(-0.6, 4, "Z"))
    snack_bag("Booth_Crisps", 8, 0.14, 0.19, c, Matrix.Translation((4.28, -2.53, 0.9665)) @ Matrix.Rotation(0.5, 4, "Z"))
    for nm, k_, lx in (("Sec_Monitor_0_ROOT", 1, 0.17), ("Sec_Monitor_1_ROOT", 3, -0.18)):
        sticky(k_, c, O[nm].matrix_world @ basis((lx, -0.0055, 0.168), (0, 1, 0), (-1, 0, 0)))
    for st, y_, z_, r in (("calllist", -2.52, 1.72, 0.02), ("evac", -1.40, 1.75, -0.015)):
        paper("Sec_Wall_" + st, st, 0.21, 0.297, basis((3.5515, y_, z_), (1, 0, 0), (0, 1, 0)) @ Matrix.Rotation(r, 4, "Z"), c, curl=0.010, seed=len(st))
        for sx in (-1, 1):
            boxes("Tape", [((-0.018, -0.008, 0), (0.018, 0.008, 0.0004))], c, plain("MAT_tape", (0.55, 0.50, 0.36), 0.35), 0, basis((3.5535, y_ + sx * 0.095, z_ + 0.142), (1, 0, 0), (0, 1, 0)) @ Matrix.Rotation(-sx * 0.7, 4, "Z"))
    paper("Sec_Wall_protocol", "protocol", 0.21, 0.297, basis((5.60, -2.9985, 1.78), (0, 1, 0), (-1, 0, 0)) @ Matrix.Rotation(0.02, 4, "Z"), c, curl=0.012, seed=3)
    board_print("Sec_Roster", c, "board_roster", basis((4.15, -0.905, 1.62), (0, -1, 0), (1, 0, 0)), 0.64, 0.55)
    vent_grille("Sec_Vent", c, basis((5.7385, -1.55, 2.28), (-1, 0, 0), (0, -1, 0)), 0.42, 0.16)
    # the arms locker: its duty sheet and a warning on the side the operator sees
    for st, y_, z_, r in (("notice_drill", -1.16, 1.52, 0.02), ("logsheet", -1.13, 1.16, -0.03)):
        mw = basis((4.7485, y_, z_), (-1, 0, 0), (0, -1, 0)) @ Matrix.Rotation(r, 4, "Z")
        paper("Sec_Locker_" + st, st, 0.20, 0.28, mw, c, curl=0.010, seed=len(st) + 2)
        lathe("Sec_Magnet", [(0.009, 0.0), (0.009, 0.004), (0.007, 0.005), (0.0, 0.005)], c, "MAT_switch_red", mw @ Matrix.Translation((0, 0.125, 0.0012)), 20)
    # the two long leads up to the wall screens
    for y_ in (-2.0, -1.45):
        tube("Sec_ScreenLead", [(5.732, y_, 1.26), (5.728, y_, 1.10), (5.733, y_ - 0.02, 0.70), (5.731, y_, 0.30), (5.733, y_ - 0.01, 0.07)], 0.004, c, "MAT_ink")


def board_print(name, c, stem, mw, w, h):
    paper(name + "_Face", stem, w, h, mw @ Matrix.Translation((0, 0, 0.008)), c, curl=0.0)
    G(MATS["MAT_print_" + stem]).set(Roughness=0.22)
    boxes(name + "_Frame", [((-w / 2 - 0.016, -h / 2 - 0.016, 0), (w / 2 + 0.016, -h / 2, 0.016)), ((-w / 2 - 0.016, h / 2, 0), (w / 2 + 0.016, h / 2 + 0.016, 0.016)), ((-w / 2 - 0.016, -h / 2, 0), (-w / 2, h / 2, 0.016)),
                            ((w / 2, -h / 2, 0), (w / 2 + 0.016, h / 2, 0.016)), ((-w / 2, -h / 2, 0), (w / 2, h / 2, 0.007)), ((-w / 2 + 0.05, -h / 2 - 0.016, 0.016), (w / 2 - 0.05, -h / 2 - 0.008, 0.065))], c, "MAT_stainless", 0.001, mw)
    for k, x in enumerate((-0.12, 0.02, 0.10)):
        m = plain(f"MAT_marker_{k}", [(0.02, 0.05, 0.3), (0.35, 0.02, 0.02), (0.02, 0.02, 0.02)][k], 0.4)
        lathe("Board_Marker", [(0.0, -0.055), (0.0075, -0.054), (0.0075, 0.03), (0.0082, 0.031), (0.0082, 0.062), (0.0, 0.063)], c, m, mw @ Matrix.Translation((x, -h / 2 + 0.0005, 0.038 + 0.006 * (k % 2))) @ Matrix.Rotation(math.pi / 2, 4, "Y"), 14)


def vent_grille(name, c, mw, w, h):
    boxes(name, [((-w / 2, -h / 2, 0), (w / 2, -h / 2 + 0.015, 0.012)), ((-w / 2, h / 2 - 0.015, 0), (w / 2, h / 2, 0.012)), ((-w / 2, -h / 2, 0), (-w / 2 + 0.015, h / 2, 0.012)), ((w / 2 - 0.015, -h / 2, 0), (w / 2, h / 2, 0.012))]
          + [((-w / 2 + 0.014, -h / 2 + 0.024 + i * 0.016, 0.003), (w / 2 - 0.014, -h / 2 + 0.032 + i * 0.016, 0.010)) for i in range(int((h - 0.04) / 0.016))], c, "MAT_metal", 0.001, mw)
    boxes(name + "_Dark", [((-w / 2 + 0.01, -h / 2 + 0.01, 0.0), (w / 2 - 0.01, h / 2 - 0.01, 0.002))], c, "MAT_ink", 0, mw)


# ---- operations room -----------------------------------------------------------------------------------------------------------
def archive_box(c, loc, rot, label, lid=True):
    mw = Matrix.Translation(loc) @ Matrix.Rotation(rot, 4, "Z")
    m = plain("MAT_archive_card", (0.30, 0.225, 0.14), 0.88)
    if "dressed" not in m:
        m["dressed"] = 1
        g = G(m)
        g.set(Normal=g.bump(g.noise(1.0, 2, 0.5, stretch=(300, 300, 8)), 0.12, 0.001))
        dress(m.name, 0.8, (0.42, 0.35, 0.25), 0.6, (0.08, 0.055, 0.03), dust=0.5, metal_edge=0.0, radius=0.004, seed=91)
    boxes("Archive_Box", [((-0.16, -0.20, 0), (0.16, 0.20, 0.25))], c, m, 0.003, mw)
    if lid:
        boxes("Archive_Lid", [((-0.166, -0.206, 0.195), (0.166, 0.206, 0.256))], c, m, 0.003, mw)
    boxes("Archive_Grip", [((-0.045, -0.2012, 0.145), (0.045, -0.1995, 0.172))], c, "MAT_ink", 0, mw)
    boxes("Archive_Label", [((-0.07, -0.2016, 0.045), (0.07, -0.2000, 0.120))], c, "MAT_paint_white", 0, mw)
    text("Archive_Text", label, 0.022, c, "MAT_ink", mw @ basis((0, -0.2018, 0.083), (0, -1, 0), (1, 0, 0)), 0.0)


def ops():
    c = sub("OPS")
    # a bin stood half inside the east wall
    for o in [o for o in O if re.match(r"^metal_trash_can(_handle_left|_handle_right|_lid)?\.001$", o.name)]:
        O.remove(o)
    drop(r"^Ops_Paper")
    zc = 0.78
    for k, (x, y, r, st) in enumerate(((-0.33, 3.925, 0.12, "logsheet"), (-0.14, 3.91, -0.10, "protocol"), (1.41, 3.91, 0.05, "calllist"), (-1.27, 3.92, -0.2, "notice_memo"))):
        z = zc + (0.0105 if k == 2 else 0.0012 * (k % 2))
        paper(f"Ops_Sheet_{k}", st, 0.21, 0.26 if k != 2 else 0.22, Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.pi + r, 4, "Z"), c, curl=0.007, seed=20 + k)
    pen("Ops_Pen", c, Matrix.Translation((-0.27, 3.95, zc + 0.0085)) @ Matrix.Rotation(0.7, 4, "Z") @ Matrix.Rotation(math.pi / 2, 4, "X"))
    paper_cup("Ops_Cup", c, (-1.02, 3.97, zc))
    snack_bag("Ops_Crisps", 5, 0.14, 0.19, c, Matrix.Translation((1.08, 3.995, zc + 0.0265)) @ Matrix.Rotation(2.3, 4, "Z"))
    for nm, k_, lx in (("Ops_Monitor_0_ROOT", 0, -0.15), ("Ops_Monitor_2_ROOT", 1, 0.16), ("Ops_Monitor_3_ROOT", 2, -0.1)):
        sticky(k_, c, O[nm].matrix_world @ basis((lx, -0.0055, 0.168), (0, 1, 0), (-1, 0, 0)))
    sticky(2, c, Matrix.Translation((0.80, 3.64, zc + 0.001)) @ Matrix.Rotation(math.pi - 0.1, 4, "Z"))
    # headset thrown down beside the microphone
    hm = Matrix.Translation((-0.62, 3.70, zc)) @ Matrix.Rotation(0.5, 4, "Z")
    tube("Ops_Headset_Band", [hm @ Vector((0.078 * math.cos(a), 0.085 * math.sin(a), 0.020 + 0.006 * math.sin(a))) for a in [i * math.pi / 10 for i in range(-1, 12)]], 0.0055, c, "MAT_rec_black", res=8)
    for s_ in (-1, 1):
        lathe("Ops_Headset_Cup", [(0.0, -0.014), (0.026, -0.013), (0.032, -0.006), (0.032, 0.004), (0.028, 0.013), (0.014, 0.014), (0.0, 0.008)], c, "MAT_rec_black", hm @ Matrix.Translation((s_ * 0.076, -0.028, 0.0335)) @ Matrix.Rotation(s_ * -math.pi / 2, 4, "Y"), 28)
    tube("Ops_Headset_Lead", [hm @ Vector((-0.09, -0.05, 0.01)), hm @ Vector((-0.12, -0.09, 0.003)), hm @ Vector((-0.06, -0.13, 0.003)), hm @ Vector((-0.10, -0.17, 0.003))], 0.0022, c, "MAT_ink", res=10)
    # the dado was one black slab: painted sheets with seams, and the racks get their lights back
    dado = plain("MAT_ops_dado", (0.085, 0.098, 0.100), 0.5)
    dress("MAT_ops_dado", 0.9, (0.24, 0.24, 0.23), 0.8, scratch=0.6, dust=0.3, seed=95, radius=0.003)
    for o in O:
        if o.name.startswith("Ops_Wainscot") and o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(dado)
    wall_panels("Ops_Dado_N", c, dado, basis((-0.78, 6.9695, 0.03), (0, -1, 0), (1, 0, 0)), 2.38, 0.86)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    leds = [plain(f"MAT_led_{n}", tuple(v * 0.3 for v in col), 0.3, emit=col, power=5) for n, col in (("g", (0.10, 1.0, 0.25)), ("a", (1.0, 0.45, 0.05)), ("b", (0.15, 0.45, 1.0)))]
    rnd = random.Random(19)
    for x0 in (1.70, 2.36):
        for z in [0.22 + 0.0475 * i for i in range(36)]:
            for k in range(rnd.choice((0, 0, 1, 1, 2, 3))):
                x = x0 + 0.02 + k * 0.016 + (0.30 if rnd.random() < 0.3 else 0)
                ok, p, n, _, ob, _ = SC.ray_cast(dg, Vector((x, 5.2, z)), Vector((0, 1, 0)), distance=1.8)
                if ok and n.y < -0.8 and p.y > 5.9:
                    boxes("Rack_LED", [((x - 0.0028, p.y - 0.0015, z - 0.0018), (x + 0.0028, p.y + 0.001, z + 0.0018))], c, leds[rnd.choice((0, 0, 0, 0, 1, 2))])
    # two operators, two chairs: the second has been re-covered
    for m_, hue, sat, val in (("Material_0.004", 0.66, 0.22, 0.30), ("Material_0.005", 0.96, 0.25, 0.30)):
        g = G(MATS[m_])
        hs = g.n("HueSaturation")
        hs.inputs["Hue"].default_value, hs.inputs["Saturation"].default_value, hs.inputs["Value"].default_value = hue, sat, val
        g.put(hs.inputs["Color"], g.cur("Base Color"))
        g.set(Base_Color=hs.outputs["Color"])
    # back wall: planning board, archive boxes, trunking, a vent, papers on the old board
    drop(r"^Ops_Board")
    board_print("Ops_Planning", c, "board_ops", basis((0.70, 6.955, 1.50), (0, -1, 0), (1, 0, 0)), 0.80, 0.60)
    trunking("Ops_Trunk_N", c, (-0.78, 6.969, 0.93), (1.60, 6.969, 0.93), (0, -1, 0))
    trunking("Ops_Trunk_Up", c, (1.40, 6.955, 0.955), (1.40, 6.955, 2.68), (0, -1, 0))
    vent_grille("Ops_WallVent", c, basis((1.02, 6.955, 2.30), (0, -1, 0), (1, 0, 0)), 0.5, 0.2)
    archive_box(c, (0.05, 6.74, 0.0), 0.06, "049 / 1860-88")
    archive_box(c, (0.07, 6.75, 0.257), -0.10, "049 / VENICE")
    archive_box(c, (0.50, 6.72, 0.0), -0.05, "AUDIO 2019")
    drop(r"^Ops_FileBox")
    archive_box(c, (-1.60, 6.62, 1.383), 0.22, "VENICE 1880")
    paper("Ops_Protocol", "protocol", 0.30, 0.424, basis((3.1385, 4.30, 1.62), (-1, 0, 0), (0, -1, 0)), c, curl=0.010, seed=31)
    terminal("classic_laptop_screen", "term_ops", "y")
    # loom of leads from the desk up into the tray by the window
    for k in range(5):
        x = -2.95 + k * 0.016
        tube("Ops_Loom", [(x, 3.235, 0.02), (x + 0.004, 3.232, 1.0), (x - 0.003, 3.232, 2.0), (x, 3.235, 2.62), (x, 3.40, 2.715), (x, 4.2, 2.72 + 0.004 * (k % 2))], 0.0055, c, "MAT_ink" if k % 3 else plain("MAT_cable_blue", (0.02, 0.06, 0.16), 0.5))
    boxes("Ops_LoomClip", [((-2.965, 3.212, z), (-2.872, 3.244, z + 0.018)) for z in (0.35, 0.75, 1.15, 1.55, 1.95, 2.35)], c, "MAT_stainless", 0.002)


# ---- screws, labels and leaks through the interrogation room -------------------------------------------------------------------
def int04_details():
    c = sub("INT04_DETAIL")
    # the keypad outside Door 04-A showed a blank green tile
    k = O["Hall_KeypadScreen"]
    lcd = plain("MAT_keypad_lcd", (0.03, 0.07, 0.04), 0.18, emit=(0.30, 0.85, 0.42), power=0.55)
    k.data.materials.clear()
    k.data.materials.append(lcd)
    for body, z, s_ in (("INT-04", 1.4160, 0.017), ("DOOR OPEN", 1.3935, 0.0125)):
        text("Hall_KeypadText", body, s_, c, "MAT_ink", basis((0.175, -3.2364, z), (0, -1, 0), (1, 0, 0)), 0.0)
    # a camera cable and clips down the north-east corner
    for x, y in ((2.93, 2.93),):
        tube("Int04_CornerCable", [(x, y, 3.33), (x + 0.004, y, 2.4), (x - 0.004, y + 0.002, 1.4), (x, y, 0.35)], 0.007, c, "MAT_ink")
        boxes("Int04_Clip", [((x - 0.013, y - 0.012, z), (x + 0.05, y + 0.05, z + 0.014)) for z in (0.5, 0.95, 1.4, 1.85, 2.3, 2.75, 3.15)], c, "MAT_stainless", 0.002)
    # grit swept into the corners
    rnd = random.Random(3)
    bm = bmesh.new()
    for _ in range(700):
        side = rnd.randrange(4)
        t, d = rnd.uniform(-2.9, 2.9), abs(rnd.gauss(0, 0.10)) + 0.02
        x, y = [(t, 2.97 - d), (t, -2.97 + d), (2.97 - d, t), (-2.97 + d, t)][side]
        if side == 1 and 0.4 < x < 1.75:
            continue
        s_ = rnd.uniform(0.0012, 0.0045)
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=s_, matrix=Matrix.Translation((x, y, 0.003 + s_ * 0.5)) @ Matrix.Diagonal((rnd.uniform(0.6, 1.4), rnd.uniform(0.6, 1.4), 0.6, 1)))
    me = bpy.data.meshes.new("Int04_Grit")
    bm.to_mesh(me)
    bm.free()
    link("Int04_Grit", me, c, plain("MAT_grit", (0.07, 0.068, 0.062), 0.95))


# =====================================================================================================================
# 6. CHECK AND SAVE
# =====================================================================================================================
def check():
    """anything new that hangs in the air: nothing within 8 mm below it, and nothing touching it on any side"""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    bad = 0
    for o in REF.all_objects:
        if o.type != "MESH" or not o.data.vertices:
            continue
        lo, hi = wbb(o)
        mid = (lo + hi) / 2
        near = False
        for d, e in ((Vector((0, 0, -1)), mid.z - lo.z), (Vector((0, 0, 1)), hi.z - mid.z), (Vector((1, 0, 0)), hi.x - mid.x), (Vector((-1, 0, 0)), mid.x - lo.x), (Vector((0, 1, 0)), hi.y - mid.y), (Vector((0, -1, 0)), mid.y - lo.y)):
            p = mid + d * (e + 0.0002)
            ok, q, *_ = SC.ray_cast(dg, p, d, distance=0.012)
            ok2, *_ = SC.ray_cast(dg, mid, d, distance=e + 0.012)
            if ok or ok2:
                near = True
                break
        if not near:
            bad += 1
            print("LOOSE?", o.name, [round(v, 3) for v in mid])
    print("CHECK loose candidates:", bad)


def main():
    surfaces()
    lights()
    doctor()
    table()
    phones()
    vending()
    kitchen()
    smith()
    notices()
    ops()
    booth()
    int04_details()
    screens()
    check()
    if FEED_SAMPLES:
        render_feeds(FEED_SAMPLES)
    for im in bpy.data.images:                                        # everything travels inside the file
        if im.source == "FILE" and not im.packed_file and im.users:
            try:
                im.pack()
            except RuntimeError as e:
                print("NOT PACKED", im.name, e)
    missing = [im.name for im in bpy.data.images if im.source == "FILE" and not im.packed_file and im.users]
    print("IMAGES not packed:", missing)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT), compress=True)
    print("SAVED", OUT)


main()
