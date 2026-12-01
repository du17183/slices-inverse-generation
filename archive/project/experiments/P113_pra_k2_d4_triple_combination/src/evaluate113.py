import sys
from core113 import *
kind,stage=sys.argv[1:3]
if kind=="p96":
    import reconstruct111 as code
    code.D=D;code.main(stage)
elif kind=="p0" or kind=="alignn":
    import property111 as code
    code.D=D;code.main(stage,kind)
elif kind=="metrics":
    import metrics111 as code
    code.D=D;code.prepare(stage)
else:
    raise ValueError(kind)
