import unittest
import tempfile
from pathlib import Path
from debate_lab.topology import ring_edges, validate_edges, edges_for, branch_order
from debate_lab.experiment import validate_config, make_tasks, pending_item, next_pending, simulate
from debate_lab.analysis import results, train_predictor
from debate_lab.store import Store


def collect(c, answer_fn=None):
    tasks = make_tasks(c)
    records = []
    while True:
        pending = next_pending(c, tasks, records)
        if not pending:
            break
        for item in pending:
            task = next(t for t in tasks if t["id"] == item["task_id"])
            choice = answer_fn(item, task) if answer_fn else simulate(c, item, task)["raw"]
            records.append({**item, "choice": choice, "status": "valid", "source": c["mode"], "raw": choice})
    return {"id": "test", "config": c, "tasks": tasks, "decisions": records, "attempts": records[:], "status": "complete", "training": None}


def cfg(**extra):
    return validate_config({'mode':'manual','model':'test','agents':5,'rounds':4,'task_count':12,'repetitions':1,'protocols':['independent','peer','ring','rewired'],'branch_order':'counterbalanced',**extra})


class TopologyTests(unittest.TestCase):
    def test_rings_have_exact_degree_no_self_edges_and_connected(self):
        for n in (5,7,9,11):
            for seed in range(20):
                edges=ring_edges(n,seed);validate_edges(n,edges,degree=2)
                self.assertEqual(edges,ring_edges(n,seed));self.assertEqual(len(edges),n)

    def test_frozen_schedule_and_shared_first_graph(self):
        c=cfg();t=make_tasks(c)[0]
        fixed=[edges_for(c,t['id'],0,'ring',r) for r in range(1,4)]
        random=[edges_for(c,t['id'],0,'rewired',r) for r in range(1,4)]
        self.assertEqual(fixed[0],fixed[1]);self.assertEqual(fixed[0],fixed[2])
        self.assertEqual(random[0],fixed[0]);self.assertNotEqual(random[0],random[1])
        self.assertEqual(c,cfg())
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d)/'lab.db');exp=store.create({'mode':'manual','model':'test','agents':5,'protocols':['independent','ring','rewired']})
            self.assertEqual(exp['config'],Store(store.path).get(exp['id'])['config'])

    def test_hidden_votes_never_enter_prompt_and_current_round_is_frozen(self):
        c=cfg();task=make_tasks(c)[0];old=['A']*5
        a=pending_item(c,task,0,'ring',1,0,old)
        hidden=next(i for i in range(1,5) if i not in [x['agent'] for x in a['peers']])
        old[hidden]='B';b=pending_item(c,task,0,'ring',1,0,old)
        self.assertEqual(a['prompt'],b['prompt']);self.assertNotEqual(a['global_other_mean'],b['global_other_mean'])
        self.assertEqual(len(a['peers']),2);self.assertNotIn(0,[x['agent'] for x in a['peers']])
        exp=collect(c);prefix=exp['decisions'][:21]
        self.assertEqual(next_pending(c,exp['tasks'],prefix)[0]['decision_id'],exp['decisions'][21]['decision_id'])

    def test_counterbalancing_rotates_all_branches(self):
        c=cfg(task_count=4);orders=[branch_order(c,t,0) for t in make_tasks(c)]
        self.assertEqual(len({tuple(x) for x in orders}),4)
        self.assertTrue(all(set(x)==set(c['protocols']) for x in orders))

    def test_primary_contrast_is_paired_with_known_sign(self):
        c=cfg()
        exp=collect(c,lambda p,t:('B' if t['answer']=='A' else 'A') if p['protocol']=='ring' else t['answer'])
        r=results(exp)['ring_contrast']
        self.assertEqual(r['paired_runs'],12)
        self.assertEqual(r['outcomes']['accuracy']['delta'],1)
        self.assertEqual(r['outcomes']['wrong_unanimity']['delta'],-1)
        self.assertEqual(r['outcomes']['accuracy']['ci95'],[1,1])

    def test_ablation_same_held_out_rows_and_no_truth_features(self):
        exp=collect(cfg())
        a=train_predictor(exp)['topology_ablation']
        self.assertEqual(a['status'],'complete');self.assertEqual(len(a['reports']),3)
        groups=[set(x) for x in a['split_groups'].values()]
        self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        for model in a['models'].values():
            self.assertFalse(any('correct' in x or 'answer_key' in x for x in model['features']))
        self.assertEqual(sum(a['rows'].values()),12*2*3*5)

    def test_symbols_no_correctness_contrast_and_small_rings_rejected(self):
        r=results(collect(cfg(study='symbols')))['ring_contrast']
        self.assertIsNone(r['outcomes']['accuracy']['delta'])
        with self.assertRaises(ValueError):cfg(agents=3)


if __name__=='__main__':unittest.main()
