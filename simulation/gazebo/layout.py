"""Room layout shared by the world generator and the ORBY brain (metres)."""

ROOM_X, ROOM_Y = 6.0, 5.0          # inside size, centred on (0, 0)
WALL_T, WALL_H = 0.10, 1.0
DOOR = (1.5, 2.4)                  # gap in the +x wall, y from .. to

# name: (centre x, centre y, size x, size y, height, colour r g b)
FURNITURE = {
    "sofa":     (-1.8,  1.75, 2.0, 0.8, 0.45, (0.55, 0.20, 0.15)),
    "bed":      ( 1.6, -1.6,  2.0, 1.4, 0.50, (0.85, 0.85, 0.90)),
    "table":    (-0.3,  1.3,  1.0, 0.6, 0.75, (0.45, 0.30, 0.18)),
    "cabinet":  (-2.65, -1.3, 0.6, 1.2, 1.00, (0.35, 0.25, 0.15)),
    "chair":    ( 1.0,  1.0,  0.45, 0.45, 0.45, (0.20, 0.35, 0.60)),
}

ROBOT_START = (-0.6, -0.6, 0.0)    # x, y, yaw
PERSON_START = (2.2, 1.0)

# Person script: walk these points (after being locked), fall at FALL_AT,
# get up after FALL_FOR seconds, then walk out of the door and away.
PERSON_ROUTE = [(1.8, 0.2), (0.5, 0.0), (-0.8, 0.2), (-1.2, -0.8), (0.2, -0.5)]
EXIT_ROUTE = [(2.5, 0.8), (2.6, 1.95), (3.4, 1.95), (5.5, 1.95)]
WALK_SPEED = 0.5                   # m/s (slow, like an elderly person)
FALL_FOR = 15.0                    # seconds lying on the floor


def walls():
    """(cx, cy, sx, sy) for the four walls, with the door gap in the +x wall."""
    hx, hy, t = ROOM_X / 2, ROOM_Y / 2, WALL_T
    out = [(0, hy + t / 2, ROOM_X + 2 * t, t), (0, -hy - t / 2, ROOM_X + 2 * t, t),
           (-hx - t / 2, 0, t, ROOM_Y)]
    d0, d1 = DOOR
    lo = (-hy + d0) / 2
    out.append((hx + t / 2, lo, t, d0 + hy))                 # +x wall below the door
    out.append((hx + t / 2, (d1 + hy) / 2, t, hy - d1))      # +x wall above the door
    return out


def blockers(min_h=0.6):
    """Boxes (x0, y0, x1, y1) that block the camera's view (tall things + walls)."""
    out = []
    for cx, cy, sx, sy, h, _ in FURNITURE.values():
        if h >= min_h:
            out.append((cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    for cx, cy, sx, sy in walls():
        out.append((cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    return out


def solids():
    """Every box the robot can bump into (x0, y0, x1, y1)."""
    out = []
    for cx, cy, sx, sy, h, _ in FURNITURE.values():
        out.append((cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    for cx, cy, sx, sy in walls():
        out.append((cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    return out
