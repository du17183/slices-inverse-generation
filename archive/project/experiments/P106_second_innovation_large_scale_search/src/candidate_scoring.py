from common106 import *

WEIGHTS=(.25,.20,.20,.15,.10,.10)
DIMENSIONS=("novelty","historical_fit","free_generation","verifiability","c2_complement","cost")
FIELDS=("candidate","family","name","source_ids","objective","mechanism","bottleneck","with_C2","with_K2","with_PRA",
        "implementation","training_and_checkpoint","required_data","planning_cost","free_generation_hypothesis_and_risk",
        "minimum_test","stop_condition","prior_work","scores","score_note","blocked_gates")

def markdown_table(headers, records):
    def fmt(x):return str(x).replace("|","∣").replace("\n"," ")
    lines=["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)]
    lines.extend("| "+" | ".join(fmt(x) for x in r)+" |" for r in records)
    return "\n".join(lines)

def parse_candidates():
    result=[]
    library={r["paper_id"]:r for r in rows(R/"P106_literature_catalog.csv")}
    for line in (D/"candidate_assessments.psv").read_text().splitlines():
        if not line.strip():continue
        record=dict(zip(FIELDS,line.split("|"),strict=True))
        numbers=[int(x) for x in record.pop("scores").split(",")]
        assert len(numbers)==6 and all(0<=x<=10 for x in numbers)
        assert all(s in library for s in record["source_ids"].split(";"))
        record["source_urls"]=";".join(library[s]["primary_url"] for s in record["source_ids"].split(";"))
        record.update(zip(DIMENSIONS,numbers,strict=True))
        record["combined"]=round(sum(w*v for w,v in zip(WEIGHTS,numbers,strict=True)),2)
        record["admission"]="EXCLUDED" if record["blocked_gates"] else "PASS"
        record["novelty_evidence"]=record["prior_work"]
        record["historical_fit_evidence"]=record["bottleneck"]
        record["free_generation_evidence"]=record["free_generation_hypothesis_and_risk"]
        record["verifiability_evidence"]=record["required_data"]+" / "+record["minimum_test"]
        record["c2_complement_evidence"]=record["with_C2"]
        record["cost_evidence"]=record["planning_cost"]
        result.append(record)
    assert len(result)>=20 and len({r["family"] for r in result})>=8
    return result

def run():
    grid=parse_candidates()
    emit(R/"P106_algorithm_candidate_catalog.csv",grid)
    emit(M/"P106_algorithm_candidate_manifest.csv",({k:r[k] for k in ("candidate","family","name","source_ids","source_urls","admission")}
          |{"definition_sha256":__import__("hashlib").sha256(r["objective"].encode()).hexdigest()} for r in grid))
    def dominates(a,b):
        return all(a[k]>=b[k] for k in DIMENSIONS) and any(a[k]>b[k] for k in DIMENSIONS)
    ranked=sorted(grid,key=lambda r:(-r["combined"],-r["novelty"],-r["verifiability"],r["candidate"]))
    filtered=[r for r in ranked if r["admission"]=="PASS"]
    for i,r in enumerate(ranked,1):
        r["raw_rank"]=i
        r["pareto_all"]=not any(dominates(s,r) for s in ranked)
        r["eligible_rank"]=filtered.index(r)+1 if r in filtered else ""
        r["pareto_admitted"]=(not any(dominates(s,r) for s in filtered)) if r in filtered else ""
    keys=("raw_rank","candidate","family","name",*DIMENSIONS,"combined","pareto_all","eligible_rank","pareto_admitted","admission","blocked_gates","score_note")
    evidence=tuple(k+"_evidence" for k in DIMENSIONS)
    emit(R/"P106_candidate_ranking.csv",({k:r[k] for k in (*keys,*evidence)} for r in ranked))
    title="# P106 候选评分与 Pareto\n\n"
    desc=("六维 0–10 为基于证据的序数评分，不是效应值或成功概率。权重按协议为 25/20/20/15/10/10。"
          "9–10 指当前范围内已有直接支持或低新增负担，6–8 指部分证据或合理但待测，3–5 指单一间接信号/重大缺口，0–2 指无适用证据或与历史同机制。"
          "具体逐维理由在 CSV。先过硬门再排序。综合分只用于审阅，没有准入者则无正式前三。"
          "全表 Pareto 边界不能替代准入。等分依次按原创性、可验证性、编号。\n\n")
    (R/"P106_candidate_ranking.md").write_text(title+desc+markdown_table(
        ("排序","编号","方法","创新","历史","生成","可验","C2","成本","加权","Pareto","未过门"),(
          [r[k] for k in ("raw_rank","candidate","name",*DIMENSIONS,"combined","pareto_all","blocked_gates")] for r in ranked))+"\n")
    body="# P106 算法候选目录\n\n"+markdown_table(("编号","候选","家族","原文","瓶颈","与 C2 的关系","预期及风险"),(
        [r[k] for k in ("candidate","name","family","source_urls","bottleneck","with_C2","free_generation_hypothesis_and_risk")] for r in grid))
    for r in grid:
        body+="\n\n## "+r["candidate"]+" "+r["name"]+"\n\n"
        body+="\n".join(f"- **{k}** {r[k]}" for k in ("objective","mechanism","with_K2","with_PRA","implementation","training_and_checkpoint",
                          "required_data","planning_cost","minimum_test","stop_condition","prior_work"))
    (R/"P106_algorithm_candidate_catalog.md").write_text(body+"\n")

if __name__=="__main__":run()

