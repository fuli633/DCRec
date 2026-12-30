"""Unified CLI entrypoint for ReChorus-DCRec experiments."""

import argparse
import os

import torch

from rechorus_dcrec import BaseRunner, DCRecGraphReader, SeqReader, init_seed, prepare_dataset, setup_logger
from rechorus_dcrec.models import MODEL_REGISTRY
from rechorus_dcrec.utils import save_json


def get_default_model_config(dataset: str, model_name: str) -> dict:
    """Dataset-aware default hyperparameters matching DCRec & ReChorus settings."""
    cfg = {
        "emb_size": 64,
        "hidden_size": 64,
        "n_layers": 2,
        "n_heads": 2,
        "inner_size": 256,
        "hidden_dropout_prob": 0.3,
        "attn_dropout_prob": 0.3,
        "graph_dropout_prob": 0.3,
        "graphcl_enable": True,
        "graphcl_coefficient": 0.1,
        "graph_view_fusion": True,
        "cl_temp": 1.0,
        "weight_mean": 0.5,
        "kl_weight": 0.01,
        "sim_group": 4,
        "num_neg": 4,
        "lr": 1e-3,
        "batch_size": 256,
        "eval_batch_size": 256,
        "epochs": 80,
        "early_stop": 10,
        # AdaDCRec defaults
        "use_fnm": True,
        "use_msgp": True,
        "use_stable_gate": True,
        "use_debiased_head": True,
        "pop_gamma": 0.2,
        "logit_scale": 14.0,
    }
    if dataset == "reddit":
        cfg["batch_size"] = 512 if model_name in ("DCRec", "AdaDCRec") else 512
        cfg["graphcl_coefficient"] = 1.0
        cfg["kl_weight"] = 1.0
        cfg["graph_dropout_prob"] = 0.3
        cfg["hidden_dropout_prob"] = 0.3
        cfg["cl_temp"] = 1.0
    elif dataset == "beauty":
        cfg["batch_size"] = 512
        cfg["graphcl_coefficient"] = 0.1
        cfg["kl_weight"] = 0.01
        cfg["graph_dropout_prob"] = 0.5
        cfg["hidden_dropout_prob"] = 0.5
        cfg["attn_dropout_prob"] = 0.1
        cfg["cl_temp"] = 1.0
    elif dataset == "sports":
        cfg["batch_size"] = 512
        cfg["graphcl_coefficient"] = 0.1
        cfg["kl_weight"] = 0.01
        cfg["graph_dropout_prob"] = 0.5
        cfg["hidden_dropout_prob"] = 0.5
        cfg["attn_dropout_prob"] = 0.3
        cfg["cl_temp"] = 1.0
    elif dataset == "ml-20m":
        cfg["batch_size"] = 512
        cfg["graphcl_coefficient"] = 0.1
        cfg["kl_weight"] = 0.01
        cfg["graph_dropout_prob"] = 0.5
        cfg["hidden_dropout_prob"] = 0.5
        cfg["attn_dropout_prob"] = 0.5
        cfg["weight_mean"] = 0.4
        cfg["cl_temp"] = 0.8

    if model_name == "POP":
        cfg["epochs"] = 0
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="reddit", choices=["reddit", "beauty", "sports", "ml-20m"])
    parser.add_argument("--model", type=str, default="DCRec", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--early_stop", type=int, default=None)
    parser.add_argument("--eval_full", action="store_true")
    parser.add_argument("--exp_tag", type=str, default="")
    parser.add_argument("--use_fnm", type=int, default=None)
    parser.add_argument("--use_msgp", type=int, default=None)
    parser.add_argument("--use_stable_gate", type=int, default=None)
    parser.add_argument("--use_debiased_head", type=int, default=None)
    parser.add_argument("--cl_temp", type=float, default=None)
    parser.add_argument("--graphcl_coef", type=float, default=None)
    parser.add_argument("--pop_gamma", type=float, default=None)
    parser.add_argument("--logit_scale", type=float, default=None)
    args = parser.parse_args()

    init_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = prepare_dataset(args.dataset)
    cfg = get_default_model_config(args.dataset, args.model)
    for k in ["epochs", "batch_size", "lr", "early_stop", "cl_temp", "pop_gamma", "logit_scale"]:
        val = getattr(args, k)
        if val is not None:
            cfg[k] = val
    if args.graphcl_coef is not None:
        cfg["graphcl_coefficient"] = args.graphcl_coef
    for k in ["use_fnm", "use_msgp", "use_stable_gate", "use_debiased_head"]:
        val = getattr(args, k)
        if val is not None:
            cfg[k] = bool(val)

    exp_name = f"{args.dataset}_{args.model}_s{args.seed}" + (f"_{args.exp_tag}" if args.exp_tag else "")
    logger = setup_logger("rechorus_logs", exp_name)
    logger.info(f"Running {exp_name} on device={device}, config={cfg}")

    if args.model in ("DCRec", "AdaDCRec"):
        reader = DCRecGraphReader(data_dir, sim_group=cfg["sim_group"])
    else:
        reader = SeqReader(data_dir)

    model_cls = MODEL_REGISTRY[args.model]
    model = model_cls(reader, cfg)

    runner = BaseRunner(
        model=model,
        reader=reader,
        device=device,
        lr=cfg["lr"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        eval_batch_size=cfg["eval_batch_size"],
        early_stop=cfg["early_stop"],
        main_metric="NDCG@10",
        save_dir="rechorus_saved",
        exp_name=exp_name,
        logger=logger,
        eval_full=args.eval_full,
    )
    res = runner.train()
    out_json = {
        "dataset": args.dataset,
        "model": args.model,
        "seed": args.seed,
        "exp_tag": args.exp_tag,
        "config": cfg,
        **res,
    }
    os.makedirs("rechorus_results", exist_ok=True)
    save_json(out_json, os.path.join("rechorus_results", f"{exp_name}.json"))


if __name__ == "__main__":
    main()
