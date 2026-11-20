"""Record a policy as GIF (Pillow) or MP4 (ffmpeg) for the presentation.

    record(policy, env_id=2, ep=episodes(2, 5)[0], path="results/videos/env2_ep0.gif")
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from PIL import Image  # noqa: E402

from common import make_env, start_episode  # noqa: E402

FPS = 10


def frames(policy, env_id, ep, max_steps=300):
    env = make_env(env_id, max_steps=max_steps, render_mode="rgb_array")
    obs, _ = start_episode(env, ep)
    out = [env.render()]
    for _ in range(max_steps):
        obs, _, term, trunc, info = env.step(int(policy(obs)))
        out.append(env.render())
        if term or trunc:
            break
    env.close()
    return out, info["evento"]


def record(policy, env_id, ep, path, fps=FPS, max_steps=300):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs, last = frames(policy, env_id, ep, max_steps)
    imgs += [imgs[-1]] * fps  # hold the last frame for a second
    if path.suffix == ".mp4":
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg not found: use .gif")
        h, w, _ = imgs[0].shape
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
                              "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(path)], stdin=subprocess.PIPE)
        for im in imgs:
            p.stdin.write(im.tobytes())
        p.stdin.close()
        p.wait()
    else:
        pil = [Image.fromarray(im) for im in imgs]
        pil[0].save(path, save_all=True, append_images=pil[1:], duration=int(1000 / fps), loop=0)
    return path, last
