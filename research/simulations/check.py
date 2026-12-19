from model import *
from math import isclose
import unittest
class Tests(unittest.TestCase):
 def test_files(self):
  for tag in 'uam':
   m=Model(layout=tag);self.assertEqual(m.disk,sum(x['size'] for x in m.h['files']));self.assertEqual(sum(s*6 for s,*rest in m.rows),m.h['token'])
  self.assertEqual(Model().disk,232979612925);self.assertAlmostEqual(Model().step(4096,warm=False)['ssd_B']-Model().step(4096,warm=False)['ple_B'],1800437760*1.002,delta=0.00001)
 def test_rates(self):
  for a in [0,.6,1,2]:
   p=routing(384,6,a);self.assertAlmostEqual(sum(p),6);self.assertTrue(max(p)<=1);self.assertAlmostEqual(sum(union(384,6,a,0,1)),6)
  self.assertAlmostEqual(sum(union(384,6,0,0,512)),384*(1-(1-6/384)**512))
 def test_kv(self):
  m=Model();self.assertEqual(m.budget(1048576)['kv_MiB']*2**20,5400203264);self.assertEqual(m.mem['gpu_kv_MiB']*2**20,25*2**20+6144)
 def test_budget(self):
  for kw in [dict(gpu_cache=5),dict(context=1024),dict(ngl=0,gpu_share=1,gpu_free=1.5,gpu_misc=.75)]:self.assertNotIn('decode',Model(**kw).report())
  with self.assertRaises(ValueError):Model().prefill(1,-1)
  with self.assertRaises(ValueError):Model(ram_cache=0,hit_override=1)
 def test_physics(self):
  for n in [0,1,21]:
   m=Model(ngl=n,overlap=1,prefetch_recall=1,prefetch_precision=1,ssd_random=5,ssd_seq=5);d=m.step(4096,trace=True)
   for r in d['layers']:
    self.assertGreaterEqual(r['critical_s']+1e-10,r['dense_s']+r['attn_s']+max(r['cpu_expert_s'],r['gpu_expert_s'])+.00032);self.assertGreaterEqual(r['critical_s'],r['io_s'])
   self.assertTrue(d['serial_s']>=d['critical_s']>=d['perfect_s']);self.assertAlmostEqual(d['h2d_B']+d['d2h_B'],d['pcie_B'])
 def test_verification(self):
  m=Model(ram_cache=0,zipf=0,retain=0,spec_len=4,accept=.75);d=m.report();self.assertAlmostEqual(d['spec_tokens'],3.05078125);self.assertAlmostEqual((d['spec_read_GB']*GB-5*d['decode']['ple_B'])/(1800437760*1.002),384*(1-(1-6/384)**5)/6);self.assertLess(d['spec_tps'],d['decode_hot'])
 def test_head(self):
  a=Model(ubatch=1,batch=1,gpu_dense=1);b=Model(ubatch=1,batch=1,gpu_dense=2);x=a.prefill(15)['pp_s']-b.prefill(15)['pp_s'];self.assertGreaterEqual(x,.33095)
 def test_warm(self):
  m=Model();self.assertLess(m.hits(512,True)[2],m.hits(1,True)[2]);self.assertLess(m.report()['decode_sustained'],m.report()['decode_hot']);self.assertGreater(m.prefill()['pp_GB'],800)
if __name__=='__main__':unittest.main(verbosity=2)
