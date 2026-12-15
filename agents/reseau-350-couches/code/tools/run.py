"""CLI: python -m tools.run <stage>"""
import argparse
import sys

from src import stages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "init", "phase1", "phase1_report", "harmonize",
                                      "identities", "router", "phase2", "votes", "router2",
                                      "lstm", "lstm_legacy", "fourth", "growth_audit",
                                      "router_sweep", "growth_wired", "newgroup",
                                      "identity_floor", "aggregation", "taille", "reg",
                                      "eval", "all"])
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--per-task", type=int, default=40000)
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--arm", type=str, default="all")
    ap.add_argument("--mode", type=str, default="unit")
    args = ap.parse_args()
    if args.stage == "data":
        stages.stage_data(per_task=args.per_task)
    elif args.stage == "init":
        stages.stage_init()
    elif args.stage == "phase1":
        stages.stage_phase1(start=args.start, count=args.layers, fresh=args.fresh)
    elif args.stage == "phase1_report":
        stages.stage_phase1_report()
    elif args.stage == "harmonize":
        stages.stage_harmonize()
    elif args.stage == "identities":
        stages.stage_identities()
    elif args.stage == "phase2":
        from src import later
        later.stage_phase2(only=args.task)
    elif args.stage == "votes":
        from src import votes
        votes.stage_votes(only=args.task)
    elif args.stage == "router2":
        from src import later
        later.stage_router_after_phase2()
    elif args.stage == "fourth":
        from src import fourth
        fourth.stage_fourth()
    elif args.stage == "growth_audit":
        from src import fourth
        fourth.stage_growth_audit()
    elif args.stage == "router_sweep":
        from src import fourth
        fourth.stage_router_sweep()
    elif args.stage == "growth_wired":
        from src import newgroup
        newgroup.stage_growth_wired()
    elif args.stage == "newgroup":
        from src import newgroup
        newgroup.stage_newgroup(arm=args.arm)
    elif args.stage == "identity_floor":
        from src import newgroup
        newgroup.stage_identity_floor()
    elif args.stage == "aggregation":
        from src import aggregate
        aggregate.stage_aggregation(args.mode, args.layers or 150)
    elif args.stage == "taille":
        from src import taille
        taille.stage_taille()
    elif args.stage == "reg":
        from src import reg
        reg.stage_reg(args.mode)
    else:
        from src import later
        getattr(later, f"stage_{args.stage}")()


if __name__ == "__main__":
    sys.exit(main())
