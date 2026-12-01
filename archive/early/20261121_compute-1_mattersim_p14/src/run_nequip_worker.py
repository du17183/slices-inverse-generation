import sys
from paired_evaluation import main

worker,n,stage=sys.argv[1:]
sys.argv=[sys.argv[0],"--index",worker,"--shards",n,"--stage",stage]
main()
