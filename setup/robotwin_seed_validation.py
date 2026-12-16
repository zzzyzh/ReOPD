"""Scene and image checks shared by expert collection and RL seed validation."""

import numpy as np


class InvalidObservationError(ValueError):
    pass


def scene_signature(env):
    actors = []
    for actor in env.scene.get_all_actors():
        pose = actor.get_pose()
        actors.append({"name": actor.get_name(), "p": pose.p.tolist(), "q": pose.q.tolist()})
    # Stable sorting retains creation order for multiple objects with the same name.
    actors.sort(key=lambda actor: actor["name"])
    return {
        "actors": actors,
        "clutter": list(env.record_cluttered_objects),
        "table_z_bias": float(env.table_z_bias),
        "wall_texture": env.wall_texture,
        "table_texture": env.table_texture,
    }


def scenes_match(expected, actual, atol=1e-4):
    if any(expected[key] != actual[key] for key in ("clutter", "wall_texture", "table_texture")):
        return False
    if abs(expected["table_z_bias"] - actual["table_z_bias"]) > 1e-8:
        return False
    if len(expected["actors"]) != len(actual["actors"]):
        return False
    for left, right in zip(expected["actors"], actual["actors"]):
        if left["name"] != right["name"] or not np.allclose(left["p"], right["p"], rtol=0, atol=atol):
            return False
        q1, q2 = np.asarray(left["q"]), np.asarray(right["q"])
        if min(np.max(np.abs(q1 - q2)), np.max(np.abs(q1 + q2))) > atol:
            return False
    return True


def validate_rgb(observation):
    images = {}
    for name, camera in observation.get("observation", {}).items():
        if "rgb" not in camera:
            continue
        rgb = np.asarray(camera["rgb"])
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0:
            raise InvalidObservationError(f"{name}: invalid RGB shape {rgb.shape}")
        if rgb.dtype != np.uint8 or not np.isfinite(rgb).all() or np.ptp(rgb) == 0:
            raise InvalidObservationError(f"{name}: invalid or constant RGB image ({rgb.dtype})")
        images[name] = {"shape": list(rgb.shape), "min": int(rgb.min()),
                        "max": int(rgb.max()), "std": float(rgb.std())}
    if "head_camera" not in images:
        raise InvalidObservationError("Missing head_camera RGB")
    return images
