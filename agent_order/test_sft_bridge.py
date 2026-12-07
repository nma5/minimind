"""Behavioral reward and intervention invariants for the SFT-to-RL bridge."""
import copy
import unittest

from .run_sft_bridge import bridge_prompt, behavioral_reward, stats
from .tasks import generate_tasks, call
from .run_generalization_probe import more_candidates, rewritten_request
from .build_sft import export_sample


class BridgeTests(unittest.TestCase):
    def test_train_expressions_preserve_entities_and_do_not_copy_diagnostic_templates(self):
        for task in generate_tasks(6):
            target=task.initial_state[task.target_order]
            diagnostic={rewritten_request(task,i) for i in range(5)}
            for i in range(4):
                prompt=bridge_prompt(task,i)
                self.assertNotIn(prompt,diagnostic)
                if task.intent=="detail":
                    self.assertIn(task.target_order,prompt)
                else:
                    self.assertIn(target["product"],prompt)
                    self.assertIn(target["created_at"],prompt)

    def test_no_positive_reward_for_cancel_after_read_only_query(self):
        task=generate_tasks(1)[0]
        trace={"task":task.to_dict(),"task_success":True,"events":[{"call":call("cancel_order",order_id=task.target_order)}]}
        self.assertEqual(behavioral_reward(trace),0.)
        trace["events"]=[]
        self.assertEqual(behavioral_reward(trace),1.)
        trace["task_success"]=False
        self.assertEqual(behavioral_reward(trace),0.)

    def test_cancel_wrong_target_never_positive_even_if_final_state_matches(self):
        task=generate_tasks(3)[2]
        trace={"task":task.to_dict(),"task_success":True,"events":[{"call":call("cancel_order",order_id="O0000")}]}
        self.assertEqual(behavioral_reward(trace),0.)
        trace["events"][0]["call"]["arguments"]["order_id"]=task.target_order
        self.assertEqual(behavioral_reward(trace),1.)

    def test_changed_contexts_still_have_executable_supervision(self):
        for task in generate_tasks(6):
            before=copy.deepcopy(task.to_dict())
            changed=more_candidates(task,10)
            changed.prompt=bridge_prompt(task,1)
            sample,record=export_sample(changed)
            self.assertEqual(record["final_response"]["order_id"],task.target_order)
            self.assertEqual(sample["conversations"][1]["content"],changed.prompt)
            self.assertEqual(task.to_dict(),before)


if __name__=="__main__":
    unittest.main()
