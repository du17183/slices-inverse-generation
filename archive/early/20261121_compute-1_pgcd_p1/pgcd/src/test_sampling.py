"""CPU tests of the native sampling equivalence and the mask error contract."""
import os
import sys
import unittest
from pathlib import Path

import torch

from constrained_decoder import sample
from prefix_graph_state import TokenGrammar, PrefixState, VoltageGraph

sys.path.insert(0,str(Path(os.environ["UPSTREAM"])/"MatterGPT/1_train_generate"))
from model import MatterGPT


class FakeForward:
    block_size=32

    def __init__(self,width):
        self.width=width
        self.calls=0

    def __call__(self,tokens,**kwargs):
        self.calls+=1
        row=torch.sin(torch.arange(self.width,dtype=torch.float32)[None,None,:]+tokens[:,:,None])
        return row,None,None,None


class Tests(unittest.TestCase):
    def test_mask_off_matches_native_and_rng(self):
        vocab={"<":0,">":1,"Si":2,"0":3,"o+o":4,"oo+":5,"+oo":6}
        fake=FakeForward(len(vocab))
        args=(fake,torch.ones((4,1),dtype=torch.long),None,None,vocab,TokenGrammar(set(vocab)))
        torch.manual_seed(281)
        receipts, errors=sample(*args,level=0,rank=0,connect=False,steps=17,temperature=.9,top_k=5,top_p=.9)
        rng=torch.get_rng_state()
        torch.manual_seed(281)
        official=MatterGPT.sample(fake,args[1],17,.9,True,5,.9)
        self.assertEqual(official.tolist(),[[p["id"] for p in row] for row in receipts])
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(errors,[None]*4)
        self.assertEqual(fake.calls,34)

    def test_raw_empty_mask_remains_failure(self):
        vocab={"<":0,">":1,"0":2,"o+o":3}
        fake=FakeForward(len(vocab))
        receipts, errors=sample(fake,torch.ones((2,1),dtype=torch.long),None,None,vocab,TokenGrammar(set(vocab)),
          level=1,rank=0,connect=False,steps=5)
        self.assertTrue(all(error["reason"]=="EMPTY_ALLOWED_SET" and error["step"]==0 for error in errors))
        self.assertEqual(fake.calls,5)
        self.assertTrue(all(len(row)==5 for row in receipts))

    def test_loops_bridges_cover_and_rank(self):
        graph=VoltageGraph()
        for _ in range(4):
            graph.atom()
        self.assertEqual(graph.lower_bound(3,True),6)
        graph.edge(0,1,(1,0,0))
        graph.edge(1,0,(-1,0,0))
        self.assertEqual(graph.rank,0)
        graph.edge(1,0,(0,0,0))
        self.assertEqual(graph.rank,1)
        self.assertEqual(graph.lower_bound(3,True),4)
        graph.edge(0,0,(0,0,1))
        graph.edge(1,1,(0,1,0))
        self.assertEqual(graph.rank,3)
        self.assertEqual(graph.components,3)

    def test_lower_dim_admitted_when_population_contract_allows(self):
        v={"<",">","Si","0","o+o","oo+","ooo"}
        state=PrefixState(TokenGrammar(v),5,rank_goal=2)
        tokens="Si 0 0 o+o 0 0 oo+ <".split()
        for i,w in enumerate(tokens):
            self.assertIn(w,state.allowed(len(tokens)-i))
            state.append(w)
        self.assertEqual(state.graph.rank,2)
        self.assertTrue(state.ended)

    def test_separate_periodic_images_not_deduplicated(self):
        graph=VoltageGraph()
        graph.atom()
        graph.atom()
        graph.edge(0,1,(0,0,0))
        graph.edge(0,1,(0,0,1))
        graph.edge(1,0,(0,0,-1))
        self.assertEqual(len(graph.keys),2)
        self.assertEqual(graph.rank,1)


if __name__=="__main__":
    unittest.main(verbosity=2)
