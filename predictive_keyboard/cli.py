"""Command line interface.

    python -m predictive_keyboard.cli prepare     # tokenize + build feature store
    python -m predictive_keyboard.cli train       # train + register a model version
    python -m predictive_keyboard.cli evaluate    # evaluate the active version
    python -m predictive_keyboard.cli suggest     # interactive top-3 suggestions
    python -m predictive_keyboard.cli retrain     # one-shot retrain (registers candidate)
    python -m predictive_keyboard.cli serve       # run the prediction API + web UI
"""

from __future__ import annotations

import argparse
import json
import sys

from . import config
from .features import FeatureStore, dataset_summary
from .registry import ModelRegistry
from .train import evaluate, load_tokens, suggest, train


def cmd_prepare(args) -> None:
    tokens, data_hash = load_tokens(args.data)
    store = FeatureStore.build(tokens, sequence_length=config.SEQUENCE_LENGTH, data_hash=data_hash)
    store.save(args.out)
    print(json.dumps(dataset_summary(store), indent=2))
    print(f"feature store written to {args.out}")


def cmd_train(args) -> None:
    train(
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        version_name=args.version,
    )


def cmd_evaluate(args) -> None:
    from .dataset import encode_dataset, make_loaders, train_val_split

    registry = ModelRegistry(config.REGISTRY_DIR)
    name = args.version or registry.get_active_version()
    model = registry.load_model(name)
    store = FeatureStore.load(config.FEATURE_STORE_DIR)
    tokens, _ = load_tokens(args.data)
    X, y = encode_dataset(tokens, store.word2idx)
    _, (X_val, y_val) = train_val_split(X, y)
    _, val_loader = make_loaders(X_val[:1], y_val[:1], X_val, y_val, batch_size=256)
    print(json.dumps({"version": name, **evaluate(model, val_loader)}, indent=2))


def cmd_suggest(args) -> None:
    registry = ModelRegistry(config.REGISTRY_DIR)
    name = args.version or registry.get_active_version()
    model = registry.load_model(name)
    store = FeatureStore.load(config.FEATURE_STORE_DIR)
    print(f"model '{name}' — type a prompt (Ctrl-D to quit)")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            sugg = suggest(model, store, line, top_k=args.top_k)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! {exc}")
            continue
        print("  " + "   ".join(f"{w} ({p:.2%})" for w, p in sugg))


def cmd_retrain(args) -> None:
    import time

    result = train(
        data_path=args.data,
        epochs=args.epochs,
        version_name=args.version,
        seed=int(time.time()) % (2**31),  # a retrain must produce a genuinely new model
    )
    registry = ModelRegistry(config.REGISTRY_DIR)
    registry.set_candidate(result["version"])
    print(f"candidate model set to '{result['version']}'")


def cmd_serve(args) -> None:  # pragma: no cover - manual entrypoint
    import uvicorn

    from .serving.app import app

    uvicorn.run(app, host=args.host, port=args.port)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="predictive_keyboard", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="tokenize corpus and build the feature store")
    p.add_argument("--data", default=config.DATA_PATH)
    p.add_argument("--out", default=config.FEATURE_STORE_DIR)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("train", help="train and register a model version")
    p.add_argument("--data", default=config.DATA_PATH)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--version", default=None)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("evaluate", help="evaluate a registered version")
    p.add_argument("--data", default=config.DATA_PATH)
    p.add_argument("--version", default=None)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("suggest", help="interactive suggestions")
    p.add_argument("--version", default=None)
    p.add_argument("--top-k", type=int, default=config.TOP_K)
    p.set_defaults(fn=cmd_suggest)

    p = sub.add_parser("retrain", help="retrain and set the result as candidate")
    p.add_argument("--data", default=config.DATA_PATH)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--version", default=None)
    p.set_defaults(fn=cmd_retrain)

    p = sub.add_parser("serve", help="run the prediction API + web UI")
    p.add_argument("--host", default=config.HOST)
    p.add_argument("--port", type=int, default=config.PORT)
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
