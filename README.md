# wiig-nli

Zero-shot NLI with a Spanish model, `Recognai/bert-base-spanish-wwm-cased-xnli`.
Taken from nlp_service (its `nli` module). FastAPI on port 8000, on GPU 0 (`NLI_DEVICE=cuda`, ~1 GB; CPU when no GPU is visible).

This is the only copy of the model on the server. `wiig-geotag` uses it from
here instead of loading its own.

| From | URL |
|---|---|
| A container on `wiig-net` | `http://wiig-nli:8000` |
| The host | None by default. `docker-compose.debug.yml` publishes `127.0.0.1:9908` while you debug |

| Endpoint | What it does |
|---|---|
| `POST /nli` | Scores each of your `hypotheses` against `text`, in order. With a `threshold`, it stops at the first one below it (AND), or with `blacklist` at the first one at or above it (exclusion). Scores only; the caller decides |
| `POST /nli/classify` | The classifier as is: `labels` sorted best first, with their `scores`. `multi_label: false` makes them compete (pick the best of N); `true` scores each on its own |
| `GET /healthz`, `GET /readyz` | Liveness; readiness once the model is loaded |

Use `hypothesis_template` when the labels are short names, e.g.
`"Este texto trata sobre {}."`; leave it at `"{}"` when they are already full
sentences. The model is Spanish: it is not reliable on other languages.

## Deploying

Part of the shared AI services on `wiig-net`. Create the network once on the
server, as an internal network, if it doesn't exist:

```sh
docker network create --internal --label org.wiig.role=shared-ai wiig-net
```

```sh
cp .env.example .env    # adjust
docker compose up -d --build
```
