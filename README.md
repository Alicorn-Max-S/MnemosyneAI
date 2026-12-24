# MnemosyneAI
A new AI memory solution.

## Run it on a server

Pushing to `main` builds an image, tests it with the real models, and publishes it to `ghcr.io/alicorn-max-s/mnemosyneai`.

On a server with Docker, start `deploy/server/compose.yaml` once (HTTPS routing, plus a connector that lets Claude run commands as root on that server), then `deploy/compose.yaml` with `HOST` set to the app's hostname. In Hostinger's Docker Manager, paste each file's contents: given a GitHub link, it may pick the other compose file. Get the link to open with:

```
echo "https://<HOST>/#token=$(docker exec mnemosyne cat /data/access_token)"
```

Then open the Settings tab and paste an Inworld or Tinker API key. Until there is one, text is saved word for word. The same tab picks the model for each job and runs the Dreamer, which otherwise runs once a day.
