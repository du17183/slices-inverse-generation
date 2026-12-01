"""Validate M0 against the original C2 on every true validation prefix."""
from collections import Counter
import random
from time import monotonic
import unittest

from scipy.special import logsumexp

from common41 import *
from constraints import Grammar
from mask30 import Masks, Prefix
from plan_decode41 import Plan, Committed, apply, shifts

G=Grammar(load(VOCAB_PATH)["stoi"])
VOCAB={i:s for s,i in G.stoi.items()}
P27_VAL=P27/"data_manifest/A_val.csv"


class Contract(unittest.TestCase):
    def test_bypass_identity_and_invalid_values(self):
        z=np.linspace(-1.,1.,len(G.stoi),dtype=np.float32)
        p=Prefix(G)
        self.assertIs(apply(z,p,Committed(),(),None),z)
        legal=Masks(G).allowed_ids(p,415)
        self.assertIs(apply(z,p,Committed(),legal,Plan(10.,3.),0.),z)
        for plan in [(-1,1),(21,4),(2,0),(10,float("nan"))]:
            with self.assertRaises(ValueError): Plan(*plan)

    def test_hazards_have_expected_directions(self):
        p=Prefix(G)
        for token in read_csv(P27_VAL)[0]["SLICES"].split():
            p.append(token)
        legal=Masks(G).allowed_ids(p,32)
        ix=legal.index(G.stoi["<"])
        scores=np.zeros(len(G.stoi),np.float32)
        def choose(d):
            adjusted=apply(scores,p,Committed(p.n*3),legal,Plan(float(p.n),d))
            competitor=next(v for v in legal if v!=G.stoi["<"])
            return adjusted[G.stoi["<"]]-adjusted[competitor]
        self.assertEqual(shifts(p,Committed(p.n*3),legal,Plan(float(p.n),3.))[ix],0.)
        self.assertLess(choose(5.),0.)
        self.assertGreater(choose(2.),0.)
        self.assertEqual(len(legal),len(set(legal)))

    def test_frozen_prefixes(self):
        begin=monotonic()
        rng=np.random.default_rng(41043)
        initial=json.dumps(rng.bit_generator.state)
        pyrng=random.getstate()
        masks=Masks(G)
        rules=Counter()
        truth_hits=Counter()
        valid=read_csv(P27_VAL)
        edges={r["group"]:int(r["edge_raw"]) for r in read_csv(DATA/"structural_plan_labels.csv")}
        max_diff=0.
        max_gain=0.
        for row in valid:
            words=row["SLICES"].split()+["<"]
            old=Prefix(G)
            new=Prefix(G)
            control=Committed()
            plan=Plan(8.,4.)
            for i,t in enumerate(words):
                before=old.phase
                l=masks.allowed_ids(old,415-i)
                l2=masks.allowed_ids(new,415-i)
                self.assertEqual(tuple(l),tuple(l2))
                self.assertEqual(set(l),{G.stoi[w] for w in old.allowed(415-i,2)})
                self.assertIn(G.stoi[t],l)
                z=np.linspace(-4.,3.,len(G.stoi),dtype=np.float32)
                zz=z.copy()
                raw=shifts(new,control,l2,plan)
                a=apply(z,new,control,l2,plan)
                self.assertTrue(np.array_equal(z,zz))
                outside=np.ones(len(G.stoi),bool)
                outside[list(l2)]=False
                self.assertTrue(np.array_equal(a[outside],z[outside]))
                self.assertEqual(new.n,old.n)
                self.assertEqual(new.coverage_bits,old.coverage_bits)
                n=control.after(new,t)
                self.assertEqual(n.edges-control.edges,int(before=="image"))
                if np.ptp(raw) > 0:
                    rules[f"differential_{before}"]+=1
                    if t=="<":truth_hits["EOS"]+=1
                    max_gain=max(max_gain,float(np.ptp(raw)))
                ar=z[list(l2)].astype(np.float64)
                ap=a[list(l2)].astype(np.float64)
                if before in {"second","image"}:
                    max_diff=max(max_diff,float(np.max(np.abs((ap-logsumexp(ap))-(ar-logsumexp(ar))))))
                    self.assertTrue(np.array_equal(a,z))
                if before=="image": self.assertEqual(np.ptp(raw),0.)
                rules[before]+=1
                control=n
                old.append(t)
                new.append(t)
            self.assertEqual(control.edges,edges[row["Group_ID"]])
        self.assertEqual(initial,json.dumps(rng.bit_generator.state))
        self.assertEqual(pyrng,random.getstate())
        dump(DATA/"m0_contract.json",dict(status="PASS",groups=len(valid),prefix_positions=sum(rules[k] for k in ("header","atoms","edge","second","image")),
                phases=rules,truth_terminal_differential=truth_hits["EOS"],max_pairwise_shift=max_gain,
                max_second_and_image_logprob_difference=max_diff,rng_unchanged=True,forward_calls=0,seconds=monotonic()-begin))


if __name__=="__main__":
    unittest.main(verbosity=2)
