"""Connect the LightMTP variants to the frozen common experiment runner."""
import argparse

import factories50
import light50


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("train","sample","validate","decision"))
    p.add_argument("arms",nargs="+")
    p.add_argument("--smoke",action="store_true")
    arg=p.parse_args()
    original=factories50.network
    factories50.network=lambda a:light50.LightMTP(a.removesuffix("_clock")) if a.startswith(("L4","L5")) else original(a)
    if arg.mode=="train":
        import mutor50
        mutor50.validate=light50.validate
        import train50
        train50.run(arg.arms[0],arg.smoke)
    elif arg.mode=="sample":
        import sample50
        sample50.run(arg.arms[0],arg.smoke)
    elif arg.mode=="validate":
        import validate50
        validate50.run(arg.arms)
    else:
        import decide50
        from study50 import RUNS, data
        assess=decide50.assess

        def inspect(arm,result):
            answer=assess(arm,result)
            origin=arm.removesuffix("_clock")
            r=data(RUNS/origin/"receipt.json")
            start=r["validation"]["0"]
            step=r["time_match"]["step"] if arm.endswith("_clock") else r["updates"]
            end=r["validation"][str(step)]
            cfg=light50.CONFIG
            rank=end["target_effective_rank"]/start["target_effective_rank"]
            concentration=end["mean_direction_norm"]
            rise=concentration-start["mean_direction_norm"]
            ok=rank>=cfg["min_rank_ratio"] and not (
                concentration>cfg["collapse_mean_norm"] and rise>=cfg["collapse_mean_norm_increment"])
            answer["checks"]["latent_diversity"]=ok
            answer["target_effective_rank_ratio"]=rank
            if not ok:
                answer["verdict"]="STOP"
            return answer

        decide50.assess=inspect
        decide50.render("LightMTP",arg.arms)


if __name__=="__main__":
    main()
