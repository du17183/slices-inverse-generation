from core112 import *
def main():
    q=read(M/"delivery_verification.json") if (M/"delivery_verification.json").exists() else {}
    label="全部正式交付验证 PASS" if q.get("status")=="PASS" else "阶段交付，完整结果尚未验证"
    readme=f"# P112 · Algorithm Combination and REVA Audit\n\n{label}。各阶段裁决与实际资源见最终报告。\n\n"
    readme+="\n".join(f"- [{p.stem.removeprefix('P112_')}](reports/{p.name})" for p in sorted(R.glob("P112_*.md")))+"\n\n"
    readme+="[封存协议](manifests/protocol.md) · [原始数据](data/) · [日志](logs/) · [源码](src/) · [身份锁](manifests/) · [SHA256](SHA256SUMS)\n"
    (H/"README.md").write_text(readme)
    paths=sorted(p for p in H.rglob("*") if p.is_file() and not p.name.startswith("SHA256SUMS") and p.name!="archive.log"
         and not p.is_relative_to(L/"cache") and not p.is_relative_to(L/"tmp") and not p.is_relative_to(L/"home")
         and "__pycache__" not in p.parts)
    tmp=H/"SHA256SUMS.tmp"
    with tmp.open("w") as f:
        for p in paths:f.write(f"{sha(p)}  {str(p.relative_to(H))}\n")
    tmp.replace(H/"SHA256SUMS")
    print("sealed",len(paths),sha(H/"SHA256SUMS"),flush=True)
if __name__=="__main__":main()
