from fetch_papers import ROOT,retrieve
import json

if __name__=="__main__":
    q=retrieve(dict(key="TransformerGrammars",arxiv="",repo="google-deepmind/transformer_grammars",
                    paper_override="https://aclanthology.org/2022.tacl-1.81.pdf"))
    (ROOT/"manifests/primary_corrections.json").write_text(json.dumps([q],indent=2)+"\n")
