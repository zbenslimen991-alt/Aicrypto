import unittest
from aicrypto.features import build_registry, vectorize, mutate_candidates, ensure_pattern_features

class FeatureTests(unittest.TestCase):
    def test_registry_starts_with_3000_specs(self):
        registry=build_registry(3000)
        self.assertEqual(len(registry),3000)
        self.assertEqual(len({x["id"] for x in registry}),3000)

    def test_mutation_generations_produce_distinct_candidates(self):
        registry=build_registry(3000)
        first=mutate_candidates(registry,10,generation=0)
        second=mutate_candidates(registry,10,generation=1)
        self.assertNotEqual([x["id"] for x in first],[x["id"] for x in second])

    def test_new_generation_recombines_validated_parent(self):
        registry=build_registry(3000)
        parents=[{"id":"parent-1","status":"validated_candidate","base":"rsi",
                  "other":"momentum","operation":"mul","window":14,"transform":"raw"}]
        candidates=mutate_candidates(registry,5,generation=7,parents=parents)
        self.assertEqual(candidates[0]["parent_id"],"parent-1")
        self.assertEqual(candidates[0]["origin"],"elite_recombination")
        self.assertTrue(all(x["parent_id"] is None or x["parent_id"]=="parent-1" for x in candidates))
        self.assertTrue(all(x["origin"] in {"elite_recombination","genetic_exploration"} for x in candidates))
        self.assertTrue(all(x["generation"]==7 for x in candidates))

    def test_mutation_archive_combinations_are_not_retested(self):
        registry=build_registry(3000)
        previous={"id":"old-rejected","status":"rejected","base":"rsi",
                  "other":"momentum","operation":"mul","window":14,"transform":"raw",
                  "walk_forward":{"average_return":-0.01,"profit_factor":0.4}}
        candidates=mutate_candidates(registry,30,generation=99,parents=[previous],stagnation=35)
        signatures={(row["base"],row["other"],row["operation"],row["window"],row["transform"])
                    for row in candidates}
        self.assertNotIn(("rsi","momentum","mul",14,"raw"),signatures)
        self.assertTrue(all(row["stagnation_at_generation"]==35 for row in candidates))

    def test_expanded_candle_patterns_are_registered_without_duplicates(self):
        registry=ensure_pattern_features(build_registry(3000))
        names={x.get("pattern") for x in registry if x.get("kind")=="candle_pattern"}
        self.assertGreaterEqual(len(names),13)
        self.assertIn("morning_star",names)
        self.assertIn("three_black_crows",names)
        self.assertEqual(len(registry),len({x["id"] for x in registry}))

    def test_vector_has_expected_length_and_finite_values(self):
        candles=[]
        for i in range(120):
            close=100+i*.1
            candles.append({"ts":i,"open":close-.05,"high":close+.2,"low":close-.2,
                            "close":close,"volume":1000+i})
        values=vectorize(candles,build_registry(3000))
        self.assertEqual(values.shape,(3000,))
        self.assertTrue(all(map(lambda x: abs(float(x))<1e20,values)))

if __name__=="__main__":unittest.main()
