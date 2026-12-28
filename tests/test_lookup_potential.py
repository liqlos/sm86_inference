import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay"))

from lookup_potential import simulate, summarize, turns


def trace(answer, tool):
    initial = list(range(100, 200))
    return dict(initial=initial, opening_addition=10, inc=[tool], caps=[len(answer)] * 2, visible=[len(answer)] * 2,
                history=[initial[-10:] + answer, tool + answer])


class LookupPotential(unittest.TestCase):
    def test_tool_output_is_not_counted_as_an_answer(self):
        data = trace(list(range(300, 340)), list(range(400, 450)))
        self.assertEqual([len(t) for t in turns(data)], [40, 40])
        data["history"][1] = data["history"][1][1:]
        with self.assertRaises(ValueError):
            list(turns(data))

    def test_copy_uses_lookup_and_new_text_does_not(self):
        data = trace(list(range(300, 340)), list(range(400, 450)))
        result = simulate(data, 12, 7, 7, 0.0)
        self.assertEqual(result["tokens"], 80)
        self.assertEqual(result["accepted"], result["proposed"])
        self.assertEqual(set(result["rows"]), {8})
        self.assertGreaterEqual(result["mtp_steps"], 40)
        self.assertGreater(summarize(result, 0.0, 80, 80)["visible_speedup"], 1)
        fresh = trace(list(range(300, 340)), list(range(400, 450)))
        fresh["history"] = fresh["history"][:1]
        self.assertEqual(simulate(fresh, 12, 7, 7, 0.0)["rows"], {})


if __name__ == "__main__":
    unittest.main()
