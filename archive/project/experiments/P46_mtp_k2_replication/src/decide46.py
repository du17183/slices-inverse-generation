"""Mechanical decision from the frozen confirmatory and guard endpoints."""
from statistics import median
from study46 import PLAN


def decide(stats):
    comparisons=stats["contrasts"]
    cells={(m["seed"],m["arm"],m["decode"]):m for m in stats["metrics"]}
    limits=dict(gain=PLAN["c2_min_pp"]/100,harm=PLAN["harm_pp"]/100,
                geometry=PLAN["geometry_min_ratio"],proxy=PLAN["proxy_margin"])
    stops=[]
    required={}
    point_guard=[]
    c2_signal=[]
    def metrics(arm,dec,name):
        table=comparisons[f"M3-{arm}:{dec}"]
        draws=[table["seeds"][str(s)][name]["delta"] for s in PLAN["seeds"]]
        return table["combined"][name],draws
    def values_present(m,deltas):
        return m["ci"] is not None and all(x is not None for x in deltas)

    for a in ("M1","M2"):
        e,vals=metrics(a,"C2","unique")
        ok=values_present(e,vals)
        stable=ok and all(v>0 for v in vals) and sum(v>=limits["gain"] for v in vals)>=2
        c2_signal.append(stable)
        required[f"C2 superiority vs {a}"]=stable and e["delta"]>=limits["gain"] and e["ci"][0]>0
        if ok and (e["ci"][1]<=0 or (sum(v<=0 for v in vals)>=2 and e["ci"][1]<=limits["gain"])):
            stops.append(f"C2 vs {a}: nonpositive across seeds or upper bound excludes useful gain")
        if ok and sum(v>=limits["gain"] for v in vals)==1 and sum(v<=0 for v in vals)==2:
            stops.append(f"C2 vs {a}: apparent useful gain confined to a single seed")
        if stable and e["delta"]>=limits["gain"]:
            other,ns=metrics(a,"C2","novel")
            if values_present(other,ns) and other["ci"][1]<0:
                stops.append(f"C2 vs {a}: more unique structures accompanied by fewer training-excluded unique")
    for a in ("M1","M2","M0"):
        for dec,m in (("C0","unique"),("C0","novel"),("C2","novel")):
            h,vs=metrics(a,dec,m)
            ok=values_present(h,vs)
            required[f"{dec} {m} vs {a} noninferiority"]=ok and h["ci"][0]>=limits["harm"]
            point_guard.append(ok and h["delta"]>=limits["harm"])
            if ok and sum(v<limits["harm"] for v in vs)>=2 and h["ci"][1]<limits["harm"]:
                stops.append(f"{dec} {m} vs {a}: clearly below noninferiority margin")
    m0,z0=metrics("M0","C2","unique")
    required["C2 vs frozen M0"]=values_present(m0,z0) and m0["delta"]>=0 and m0["ci"][0]>=limits["harm"]

    point_guard.append(values_present(m0,z0) and m0["delta"]>=limits["harm"])

    every_geo=[]
    for d in ("C0","C2"):
        cs=comparisons[f"M3-M1:{d}"]
        ratios=[cs["seeds"][str(s)]["geometry_ratio"] for s in PLAN["seeds"]]
        geo=all(x is not None for x in ratios)
        required[f"{d} geometry"]=geo and min(ratios)>=limits["geometry"]
        point_guard.append(geo and sum(ratios)/3>=limits["geometry"])
        every_geo.append(ratios)
        if geo and sum(x<limits["geometry"] for x in ratios)>=2 and sum(ratios)/3<limits["geometry"]:
            stops.append(f"{d}: geometry ratio under 90% in at least two seeds")
        for a in ("M1","M2"):
            p,pv=metrics(a,d,"proxy_mae")
            ok=values_present(p,pv)
            coverage=all((cells[s,b,d]["rate_proxy_coverage"] or 0)>=PLAN["proxy_min_coverage"]
                         for s in PLAN["seeds"] for b in ("M3",a))
            required[f"{d} proxy vs {a}"]=ok and max(pv)<=limits["proxy"] and coverage
            point_guard.append(ok and p["delta"]<=limits["proxy"] and coverage)
            if ok and coverage and sum(v>limits["proxy"] for v in pv)>=2 and p["ci"][0]>limits["proxy"]:
                stops.append(f"{d} proxy MAE vs {a}: more than 0.05 eV/atom deterioration")
    clocks={(r["round_id"],r["arm"],r["decode"]):r for r in stats["timing"]}
    speed={d:median([clocks[i,"M3",d]["reasonable_unique_per_min"] for i in range(1,4)])
             /median([clocks[i,"M1",d]["reasonable_unique_per_min"] for i in range(1,4)])
           for d in ("C0","C2")}
    required["C2 throughput panel"]=speed["C2"]>=PLAN["throughput_min_ratio"]
    status=("STOP" if stops else "GO" if all(required.values()) else
           "CONDITIONAL GO" if all(c2_signal) and all(point_guard) else "INCONCLUSIVE")
    return dict(status=status,required=required,stops=stops,geometry_ratios=every_geo,
                throughput_ratio=speed,c2_positive_in_all=c2_signal,novelty_class="A")
