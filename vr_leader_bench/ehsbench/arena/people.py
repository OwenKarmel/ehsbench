"""The person at the bench: an NVIDIA Isaac Sim character in scrubs, posed standing at the bench.

The character (F_Medical_01, from Isaac Sim's public asset library, People/Characters) is a skinned mesh in a
T-pose. Isaac Sim's People animation clips use a different skeleton, so instead of retargeting one, this module
poses the character's own skeleton: shoulders down and forward, elbows bent, hands in front at bench height,
head tipped towards the bench. The pose is a one-frame UsdSkel animation in a small wrapper layer that references
the downloaded character.

The character and its textures (~35 MB) are downloaded once into the cache (they are not in this repository:
they come under the Isaac Sim asset licence). Needs network access on first use.
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/People/Characters"
CHARACTER = "F_Medical_01"
FILES = (f"{CHARACTER}.usd", "textures/female_adult_medical_01_BaseColor.png",
         "textures/female_adult_medical_01_Normal.png", "textures/female_adult_medical_01_ORM.png")
FORWARD = (0.0, -1.0, 0.0)   # the character faces -y in its own frame, z up, metres
POSE_VERSION = "3"

# (joint leaf name, world axis in the character frame, degrees), applied in order, each about the joint itself.
# Left is +x. Lowering an arm turns it about y; swinging it forward (-y) turns it about -x for a hanging arm.
POSE = (
    ("Spine01", (1.0, 0.0, 0.0), 12.0),      # lean a little towards the bench
    ("L_Upperarm", (0.0, 1.0, 0.0), 80.0),   # arms down from the T-pose ...
    ("R_Upperarm", (0.0, 1.0, 0.0), -80.0),
    ("L_Upperarm", (1.0, 0.0, 0.0), -15.0),  # ... and a little forward
    ("R_Upperarm", (1.0, 0.0, 0.0), -15.0),
    ("L_Forearm", (1.0, 0.0, 0.0), -38.0),   # elbows bent: forearms forward and down
    ("R_Forearm", (1.0, 0.0, 0.0), -38.0),
    ("L_Forearm", (0.0, 0.0, 1.0), -18.0),   # hands in towards the middle
    ("R_Forearm", (0.0, 0.0, 1.0), 18.0),
    ("Head", (1.0, 0.0, 0.0), 16.0),         # looking down at the bench
)


def download(directory: Path) -> Path:
    """The character's USD in ``directory`` (downloaded with its textures on first use)."""
    for name in FILES:
        path = directory / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(f"{ASSET_ROOT}/{CHARACTER}/{name}", timeout=120) as response:
                tmp.write_bytes(response.read())
            tmp.rename(path)
    return directory / FILES[0]


def write_posed(path: Path, character_usd: Path) -> None:
    """A layer whose default prim /person references the character and holds it in POSE.

    The person stands on z = 0 of /person, facing -y.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

    source = Usd.Stage.Open(str(character_usd))
    skel_prim = next(p for p in source.Traverse() if p.GetTypeName() == "Skeleton")
    skeleton = UsdSkel.Skeleton(skel_prim)
    joints = list(skeleton.GetJointsAttr().Get())
    query = UsdSkel.Cache().GetSkelQuery(skeleton)
    world = list(query.ComputeJointSkelTransforms(Usd.TimeCode.Default(), True))   # rest pose, skeleton space
    topology = query.GetTopology()
    parents = [topology.GetParent(i) for i in range(len(joints))]
    leaf_index = {name.split("/")[-1]: i for i, name in enumerate(joints)}

    def subtree(root: int) -> list[int]:
        prefix = joints[root] + "/"
        return [root] + [i for i, name in enumerate(joints) if name.startswith(prefix)]

    for leaf, axis, degrees in POSE:
        j = leaf_index[leaf]
        pivot = world[j].ExtractTranslation()
        # Row vectors (USD): p' = p * M. Move the pivot to the origin, rotate, move back.
        move = Gf.Matrix4d().SetTranslate(-pivot) * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*axis), degrees)) \
            * Gf.Matrix4d().SetTranslate(pivot)
        for k in subtree(j):
            world[k] = world[k] * move
    local = []
    for i, m in enumerate(world):
        local.append(m if parents[i] < 0 else m * world[parents[i]].GetInverse())
    translations, rotations, scales = UsdSkel.DecomposeTransforms(Vt.Matrix4dArray(local))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/person")
    stage.SetDefaultPrim(root.GetPrim())
    character = stage.DefinePrim("/person/character")
    character.GetReferences().AddReference(str(Path(character_usd).resolve()))
    pose = UsdSkel.Animation.Define(stage, "/person/pose")
    pose.CreateJointsAttr(Vt.TokenArray(joints))
    pose.CreateTranslationsAttr(translations)
    pose.CreateRotationsAttr(rotations)
    pose.CreateScalesAttr(scales)
    # The skeleton's path inside the reference: the character file's default prim maps onto /person/character.
    default = source.GetDefaultPrim().GetPath()
    skel_path = Sdf.Path("/person/character").AppendPath(skel_prim.GetPath().MakeRelativePath(default))
    binding = UsdSkel.BindingAPI.Apply(stage.OverridePrim(skel_path))
    binding.CreateAnimationSourceRel().SetTargets([pose.GetPath()])
    stage.GetRootLayer().Save()


def person_usd(cache: Path) -> Path:
    """The posed person's USD, building it (and downloading the character) on first use."""
    character = download(cache / CHARACTER)
    posed = cache / f"{CHARACTER}_bench_pose_v{POSE_VERSION}.usda"
    if not posed.exists():
        write_posed(posed, character)
    return posed


def hand_positions(posed: Path) -> dict[str, tuple[float, float, float]]:
    """Where the posed hands are (character frame), for checking the pose against the bench."""
    from pxr import Usd, UsdSkel

    stage = Usd.Stage.Open(str(posed))
    skel = UsdSkel.Skeleton(next(p for p in stage.Traverse() if p.GetTypeName() == "Skeleton"))
    query = UsdSkel.Cache().GetSkelQuery(skel)
    joints = list(skel.GetJointsAttr().Get())
    xf = query.ComputeJointSkelTransforms(Usd.TimeCode.Default())
    out = {}
    for name, m in zip(joints, xf):
        leaf = name.split("/")[-1]
        if leaf in ("L_Hand", "R_Hand", "Head", "L_Forearm"):
            out[leaf] = tuple(round(v, 3) for v in m.ExtractTranslation())
    return out


if __name__ == "__main__":
    import sys

    from .usd_assets import CACHE

    posed = person_usd(CACHE / "people")
    print(posed, hand_positions(posed))
    sys.exit(0)
