import os
import time
import unittest
from collections import deque
from types import SimpleNamespace
import numpy as np
import torch
from common107 import *
from benchmark import compare, run_phase, draw, p16
from request_state_manager import Request, SlotRegistry, Status, stream
from active_row_compaction import active_rows, validate_compaction
from continuous_batching import choose, claim
import c2_aware_scheduler as aware
from kv_cache_compaction import SlotKV, compact_cache
from kv import KVDecoder
from mask30 import Masks, Prefix
from model import MatterGPT, MatterGPTConfig

GRAMMAR=p16.p15.Grammar(read(stage(100)/"manifests/vocabulary.json"))
def jobs(n):
    return [dict(request_id=f"mock-{i}",candidate_id=i,rng=211+i,target_system=p16.p15.SYSTEMS[i%7],
                 condition=dict(formation_energy_per_atom=-1.+i/10.)) for i in range(n)]

def tiny():
    torch.manual_seed(7629)
    cfg=MatterGPTConfig(183,415,num_props=1,n_layer=1,n_head=2,n_embd=16,use_flash_attn=False)
    return MatterGPT(cfg).eval()

def currents(n):
    rows=[Request(s,Prefix(GRAMMAR)) for s in jobs(n)]
    registry=SlotRegistry(n)
    for j,r in enumerate(rows):r.enter(registry.acquire(r),0,0.)
    return rows,registry

class Contract(unittest.TestCase):
    def statuses(self,n,fin,stat=Status.EOS):
        rows,reg=currents(n)
        for i in fin:rows[i].finish(stat,1.)
        kept=active_rows(rows)
        validate_compaction(rows,kept)
        reg.verify(kept)
        for i in fin:reg.release(rows[i])
        return [r.spec["candidate_id"] for r in kept]

    def test_all_eos(self):self.assertEqual(self.statuses(4,range(4)),[])
    def test_first_eos(self):self.assertEqual(self.statuses(4,[0]),[1,2,3])
    def test_last_eos(self):self.assertEqual(self.statuses(4,[3]),[0,1,2])
    def test_staggered_eos(self):self.assertEqual(self.statuses(5,[0,2,3]),[1,4])
    def test_simultaneous_two(self):self.assertEqual(self.statuses(5,[0,1]),[2,3,4])
    def test_c2_terminates(self):self.assertEqual(self.statuses(2,[0],Status.C2),[1])
    def test_timeout(self):self.assertEqual(self.statuses(2,[0],Status.TIMEOUT),[1])
    def test_exception(self):self.assertEqual(self.statuses(2,[0],Status.ERROR),[1])
    def test_one_left(self):self.assertEqual(self.statuses(3,[0,1]),[2])
    def test_empty(self):self.assertEqual(active_rows([]),[])
    def test_cancel(self):self.assertEqual(self.statuses(2,[0],Status.CANCELLED),[1])

    def test_slot_reuse(self):
        rows,registry=currents(2)
        slot=rows[0].slot
        rows[0].finish(Status.EOS,0)
        registry.release(rows[0])
        spec=jobs(3)[2]
        new=Request(spec,Prefix(GRAMMAR))
        new.enter(registry.acquire(new),1,1)
        self.assertEqual(new.slot,slot)
        self.assertEqual(new.position,0)
        self.assertEqual(new.prefix.coverage_bits,0)
        with self.assertRaises(ValueError):rows[0].enter(slot,1,1)

    def test_consecutive_compactions(self):
        rows,registry=currents(4)
        for j in (1,0,3):
            rows[j].finish(Status.EOS,1)
            registry.release(rows[j])
            registry.verify(active_rows(rows))
        self.assertEqual([r.identity for r in active_rows(rows)],["mock-2"])

    def test_rng_identity_and_batch_order(self):
        specs=jobs(3)
        self.assertTrue(np.array_equal(stream(specs[1]),stream(specs[1])))
        self.assertFalse(np.array_equal(stream(specs[0]),stream(specs[1])))
        self.assertFalse(np.array_equal(stream(specs[1]),stream(specs[1]|{"request_id":"different"})))
        probs=torch.tensor([[0.,.1,.9],[.1,.2,.7],[.5,.5,0.]])
        u=torch.from_numpy(np.asarray([stream(s)[8] for s in specs]))
        perm=[2,0,1]
        self.assertEqual(draw(probs,u)[perm].tolist(),draw(probs[perm],u[perm]).tolist())

    def test_dynamic_admission(self):
        rows,registry=currents(4)
        left=deque(rows[:2])
        self.assertEqual(claim(left,rows[2:],1),[rows[0]])
        self.assertEqual(list(left),[rows[1]])

    def test_scheduler_uses_current_closure(self):
        rows,_=currents(24)
        for r in rows:
            r.generated.extend([0]*60)
            r.last_iteration=0
        rows[-1].prefix.phase="edge"
        rows[-1].prefix.n=1
        rows[-1].prefix.coverage_bits=1
        self.assertIn(rows[-1],aware.choose(rows,20,1))
        self.assertNotIn(rows[-1],aware.choose(rows,20,1,use_c2=False))
        self.assertEqual(choose(rows,20,1)[0].identity,"mock-0")

    def test_age_guard(self):
        rows,_=currents(31)
        rows[-1].last_iteration=0
        for r in rows[:-1]:r.last_iteration=3
        self.assertIn(rows[-1],aware.choose(rows,20,4))

    def test_c2_masks_real_trajectory(self):
        from policies import allowed
        path=stage(104)/"generated/10401_MLE/block_000.json"
        masks=Masks(GRAMMAR)
        examples=read(path)["records"]
        checks=0
        for r in examples:
            pref=Prefix(GRAMMAR)
            for i,t in enumerate(r["token_ids"]):
                mode=allowed(pref,415-i,"C2")
                fast=masks.allowed_ids(pref,415-i)
                self.assertEqual(set(fast),{GRAMMAR.stoi[x] for x in mode})
                self.assertIn(t,fast)
                pref.append(GRAMMAR.itos[t])
                checks+=1
        self.assertEqual(checks,8300)

    def test_endpoints_c2_not_interchangeable(self):
        masks=Masks(GRAMMAR)
        rows,_=currents(2)
        for a in rows:a.prefix.phase="edge"
        rows[0].prefix.n=2
        rows[0].prefix.coverage_bits=1
        rows[1].prefix.n=1
        rows[1].prefix.coverage_bits=1
        eos=GRAMMAR.stoi["<"]
        self.assertNotIn(eos,masks.allowed_ids(rows[0].prefix,4))
        self.assertIn(eos,masks.allowed_ids(rows[1].prefix,4))
        self.assertEqual(masks.allowed_ids(rows[0].prefix,2),())

    @torch.inference_mode()
    def test_dense_cache_all_layers(self):
        model=tiny()
        cache=KVDecoder(model)
        b=3
        p=torch.rand(b,1)
        s=torch.eye(7)[:b]
        x=torch.randint(0,183,(b,3))
        for i in range(1,4):cache(x[:,:i],p,s)
        self.assertEqual(set(cache.storage),{(0,1),(1,1)})
        saved={k:tuple(t.clone() for t in v) for k,v in cache.storage.items()}
        perm=torch.tensor([2,0])
        count=compact_cache(cache,perm)
        self.assertGreater(count,0)
        for key,pair in cache.storage.items():
            for i,a in enumerate(pair):self.assertTrue(torch.equal(a[:,:,:4],saved[key][i][perm,:,:4]))
        next_token=torch.tensor([[15],[17]])
        x=torch.cat((x[perm],next_token),1)
        out=cache(x,p[perm],s[perm])[0]
        ref=KVDecoder(model)
        for i in range(1,5):other=ref(x[:,:i],p[perm],s[perm])[0]
        torch.testing.assert_close(out,other,rtol=1e-6,atol=1e-7)

    @torch.inference_mode()
    def test_mixed_position_and_reused_slot(self):
        model=tiny()
        old=KVDecoder(model)
        new=KVDecoder(model)
        slate=SlotKV(model,4)
        p=torch.tensor([[-1.],[-.5]])
        s=torch.eye(7)[:2]
        x=torch.tensor([[2,3,13],[11,19,17]])
        slate.prefill([0],p[:1],s[:1])
        for i in range(2):
            slate.decode([0],[i],x[:1,i:i+1])
            old(x[:1,:i+1],p[:1],s[:1])
        slate.prefill([3],p[1:],s[1:])
        a=slate.decode([3,0],[0,2],torch.tensor([[11],[13]]))
        ref=torch.cat((new(x[1:,:1],p[1:],s[1:])[0],old(x[:1,:3],p[:1],s[:1])[0]),0)
        torch.testing.assert_close(a,ref,rtol=1e-6,atol=1e-7)
        slate.prefill([0],p[1:],s[1:])
        fresh=slate.decode([0],[0],x[1:,:1])
        torch.testing.assert_close(fresh,ref[:1],rtol=1e-6,atol=1e-7)

    @torch.inference_mode()
    def test_cpu_end_to_end_four_arms(self):
        specs=jobs(34)
        base=tiny()
        dev=torch.device("cpu")
        fault={("mock-0",1):Status.CANCELLED,("mock-25",3):Status.ERROR,("mock-33",1):Status.TIMEOUT}
        a=run_phase("B0",specs,base,GRAMMAR,dev,trace=True,faults=fault)
        for arm in ("B1","B2","B3","B2-resident","B3-noC2"):
            r=run_phase(arm,specs,base,GRAMMAR,dev,trace=True,faults=fault)
            x=compare(a,r,arm)
            self.assertFalse([v for v in x if not v["equivalent"]],x[:2])
            self.assertEqual(len(r["records"]),34)
            self.assertTrue(all(v["post_terminal_rows"]==0 for v in r["iterations"]))

if __name__=="__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(1)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    t=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    save(MANIFEST/"cpu_gate.json",dict(result="PASS" if result.wasSuccessful() else "STOP",n=result.testsRun,seconds=time.monotonic()-t,
              failures=[(x.id(),s) for x,s in result.failures],errors=[(x.id(),s) for x,s in result.errors]))
    raise SystemExit(not result.wasSuccessful())

