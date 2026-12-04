"""Assemble the public Hugging Face Space for the roads story (static SDK) from story/roads/index.html and the assets
made by scripts/build_road_story.py + scripts/build_road_strip_assets.py, then optionally upload it.

As scripts/build_space.py does for the buildings story: a full HTML document (the artifact host adds the skeleton) and
a self-hosted copy of deck.gl, so the Space depends on nothing outside Hugging Face except Google Fonts.

  python scripts/build_road_space.py story/roads out/road_space [--upload Rootkit29/spacenet-roads-speedrun]
"""
import shutil
import sys
import urllib.request
from pathlib import Path

DECK = "https://unpkg.com/deck.gl@9.1.12/dist.min.js"
CARD = """---
title: SpaceNet Roads Speedrun
emoji: 🛣️
colorFrom: gray
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: cc-by-sa-4.0
short_description: Can 2026 AI map roads better than the 2018 champion?
---

# SpaceNet Roads Speedrun

Part 2 of the SpaceNet Speedrun. SpaceNet 3 (2018) asked for the road networks of Las Vegas, Paris, Shanghai and
Khartoum from 30 cm satellite imagery. We reran the 2018 winner's own code on the same test images and compared it
with 2026 models. The page then maps the road network of a whole Las Vegas image strip and compares it with
OpenStreetMap.

* Part 1, buildings: [Rootkit29/spacenet-speedrun](https://huggingface.co/spaces/Rootkit29/spacenet-speedrun)
* Code, results and full write-up: [github.com/dlindenbaum/Spacenet-Speedrun](https://github.com/dlindenbaum/Spacenet-Speedrun)

Imagery and labels: SpaceNet (Maxar, CosmiQ Works), CC BY-SA 4.0. OpenStreetMap data via Overture Maps (ODbL).
"""
ASSETS = ("data.json", "thumb.jpg", "tiles", "ends", "strip")


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    shutil.rmtree(out, ignore_errors=True)
    (out / "vendor").mkdir(parents=True)
    for a in ASSETS:
        (shutil.copytree if (src / a).is_dir() else shutil.copy)(src / a, out / a)
    (out / "vendor/deck.gl-9.1.12.min.js").write_bytes(urllib.request.urlopen(DECK, timeout=120).read())

    body = (src / "index.html").read_text().replace('<link rel="artifact-thumbnail" href="thumb.jpg">\n', "")
    body = body.replace(DECK, "vendor/deck.gl-9.1.12.min.js")
    i = body.index('<div class="app">')
    head_extra = (
        '<meta property="og:title" content="SpaceNet Roads Speedrun">\n'
        '<meta property="og:description" content="Can AI from 2026 map roads from space better than the 2018 '
        'champion? A faithful rerun, one new idea, and 4,000 km of Las Vegas roads.">\n'
        '<meta property="og:image" content="thumb.jpg">\n'
        "<style>:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}"
        " body{margin:0} img{max-width:100%} [hidden]{display:none!important}</style>\n")
    html = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            + body[:i] + head_extra + "</head>\n<body>\n" + body[i:] + "\n</body>\n</html>\n")
    (out / "index.html").write_text(html)
    (out / "README.md").write_text(CARD)
    print("built", sum(1 for f in out.rglob("*") if f.is_file()), "files")
    if "--upload" in sys.argv:
        from huggingface_hub import HfApi

        repo = sys.argv[sys.argv.index("--upload") + 1]
        api = HfApi()
        api.create_repo(repo, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        print(api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(out), commit_message="Roads story map"))


if __name__ == "__main__":
    main()
