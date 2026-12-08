"""ClearScribe on a Hugging Face ZeroGPU Space.

ZeroGPU Spaces only accept the Gradio SDK, which starts this file. It downloads a pinned commit of
https://github.com/chemyukti/clearscribe and serves its Flask app (clearscribe_app/) on port 7860.

All models run on the CPU: a minute of audio takes a few seconds there, and CPU time does not count
against each visitor's small daily ZeroGPU quota.
"""

import io
import os
import sys
import tarfile
import urllib.request

try:  # On ZeroGPU, `spaces` must be imported before torch.
    import spaces
except ImportError:  # running somewhere else
    spaces = None

COMMIT = os.environ.get("CLEARSCRIBE_COMMIT", "74a91ab09a4619b9fea790048be48d656ad5bda1")
CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clearscribe-src")


def fetch_code():
    if os.path.isdir(os.path.join(CODE_DIR, "clearscribe_app")):
        return
    url = f"https://codeload.github.com/chemyukti/clearscribe/tar.gz/{COMMIT}"
    with urllib.request.urlopen(url, timeout=120) as response:
        tar = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    members = []
    for member in tar.getmembers():
        if "/" in member.name and (member.isfile() or member.isdir()):
            member.name = member.name.split("/", 1)[1]
            members.append(member)
    tar.extractall(CODE_DIR, members=members)


if spaces is not None:
    @spaces.GPU(duration=10)
    def _gpu_check():
        """ZeroGPU needs at least one GPU function at startup; ClearScribe itself runs on the CPU."""
        import torch
        return torch.cuda.is_available()


os.environ.setdefault("CLEARSCRIBE_APP_DEVICE", "cpu")
fetch_code()
sys.path.insert(0, CODE_DIR)

from a2wsgi import WSGIMiddleware  # noqa: E402
from clearscribe_app.app import create_app  # noqa: E402
from clearscribe_app.download_models import main as download_models  # noqa: E402

download_models()  # first start only; afterwards the models come from the cache
flask_app = WSGIMiddleware(create_app(), workers=4)


async def app(scope, receive, send):
    """ASGI entry point: answers the server's lifespan events and passes HTTP to Flask."""
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    else:
        await flask_app(scope, receive, send)


if spaces is not None:
    # Runs ZeroGPU's startup report (which finds the GPU function above) when the server starts.
    from spaces.zero import ZeroGPUMiddleware

    app = ZeroGPUMiddleware(app)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), lifespan="on",
                timeout_keep_alive=600)
