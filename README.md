# MnemosyneAI
A new AI memory solution.

## Run it on a server

Pushing to `main` builds an image, tests it with the real models, and publishes it to `ghcr.io/alicorn-max-s/mnemosyneai`.

On a server with Docker, start `deploy/server/compose.yaml` once (HTTPS routing, plus a connector that lets Claude run commands as root on that server), then `deploy/compose.yaml` with `HOST` set to the app's hostname. In Hostinger's Docker Manager, paste each file's contents: given a GitHub link, it may pick the other compose file. By default facts are extracted through Inworld: set `INWORLD_API_KEY`. To use Tinker, set `MNEMOSYNE_LLM_PROVIDER=tinker` and `TINKER_API_KEY`. Get the link to open with:

```
echo "https://<HOST>/#token=$(docker exec mnemosyne cat /data/access_token)"
```
