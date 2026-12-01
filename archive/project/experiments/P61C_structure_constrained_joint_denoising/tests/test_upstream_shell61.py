"""Execute the official CFG gap normalizer without the external native binding."""
import ast
import math
from typing import Tuple

from common61 import H

code=H/"official_repositories/constrained-diffusion/constrained_diffusion/constrain_utils.py"
tree=ast.parse(code.read_text())
nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in
       {"EOSType","partial_output_and_gaps_from_tokens","partial_output_from_tokens"}]
ns=dict(math=math,Tuple=Tuple)
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(code),"exec"),ns)
ns["EOS"]=ns["EOSType"]()
f=ns["partial_output_and_gaps_from_tokens"]
e=ns["EOS"]
assert f(["U",None,"V",None,e])==([("U",0),("V",1)],False,False,1)
assert f([None,"a","b",e])==([("ab",1)],True,True,0)
assert f(["A",None,"B",None])==([("A",0),("B",1)],False,False,math.inf)
assert ns["partial_output_from_tokens"]([None,"a",None,"b",e])==(["a","b"],True,True)
print("4 upstream gap normalization / EOS tests PASS; full Rust completion engine not executed")
