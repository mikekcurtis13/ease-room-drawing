"""Standalone example: build a gabled room with a stage, flush glass inset, and audience area."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ease_cad import RoomModel


def build_example(out_dir: Path) -> Path:
    m = RoomModel(units="ft")

    # Room shell: width 50 ft (X: -25 -> +25), house Y: -60 -> 0, stage bay Y: 0 -> +18
    outline = [
        (-25.0, -60.0),
        (25.0, -60.0),
        (25.0, 18.0),
        (-25.0, 18.0),
    ]

    # Gable roof: 18 ft at side walls, 24 ft at X = 0 ridge
    def roof_z(x: float, y: float) -> float:
        return 24.0 - (6.0 / 25.0) * abs(x)

    # Floor
    m.floor(outline, z=0.0, layer="FLOOR")

    # Walls: build 3 walls via wall() and the right wall with a flush glass window inset
    # Back wall (y = -60, normal +Y)
    m.wall(
        (-25.0, -60.0),
        (25.0, -60.0),
        z_bottom=0.0,
        z_top=roof_z,
        layer="WALLS",
        normal=(0.0, 1.0, 0.0),
        gable_points=[(0.0, -60.0, roof_z(0.0, -60.0))],
    )
    # Upstage wall (y = +18, normal -Y)
    m.wall(
        (25.0, 18.0),
        (-25.0, 18.0),
        z_bottom=0.0,
        z_top=roof_z,
        layer="WALLS",
        normal=(0.0, -1.0, 0.0),
        gable_points=[(0.0, 18.0, roof_z(0.0, 18.0))],
    )
    # Left wall (x = -25, normal +X)
    m.wall((-25.0, 18.0), (-25.0, -60.0), z_bottom=0.0, z_top=18.0, layer="WALLS", normal=(1.0, 0.0, 0.0))

    # Right wall (x = +25, normal -X) with a large flush glass window (y: -45 -> -15, z: 4 -> 14)
    right_wall_outer = [
        (25.0, -60.0, 0.0),
        (25.0, 18.0, 0.0),
        (25.0, 18.0, 18.0),
        (25.0, -60.0, 18.0),
    ]
    glass_window = [
        (25.0, -45.0, 4.0),
        (25.0, -15.0, 4.0),
        (25.0, -15.0, 14.0),
        (25.0, -45.0, 14.0),
    ]
    m.face_with_insets(
        right_wall_outer,
        layer="WALLS",
        insets=[(glass_window, "GLASS")],
        normal=(-1.0, 0.0, 0.0),
    )

    # Sloped gable ceiling planes
    m.ceiling([(-25.0, -60.0), (0.0, -60.0), (0.0, 18.0), (-25.0, 18.0)], z=roof_z, layer="CEILING")
    m.ceiling([(0.0, -60.0), (25.0, -60.0), (25.0, 18.0), (0.0, 18.0)], z=roof_z, layer="CEILING")

    # Stage prism inside the upstage bay (skip_sides=[2] omits the back face flush with y=+18 wall)
    m.prism(
        [(-20.0, 0.0), (20.0, 0.0), (20.0, 18.0), (-20.0, 18.0)],
        z_bottom=0.0,
        z_top=3.0,
        layer="STAGE",
        skip_sides=[2],
    )

    # Audience seating area at floor level
    m.audience([(-22.0, -56.0), (22.0, -56.0), (22.0, -4.0), (-22.0, -4.0)], z=0.0, layer="AUDIENCE")

    dxf_path, _ = m.save(out_dir / "example_gabled_room.dxf")
    return dxf_path


if __name__ == "__main__":
    out = build_example(Path(__file__).resolve().parent / "output")
    print(f"Built example room -> {out}")
