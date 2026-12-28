Branch simulation (offline, fake data; no API):
T1 R1 accepted, R2 rejected -> P=R1 candidate; producing_round=1; evidence from R2 records (parent==P) = 1 record
T2 R2 new candidate promoted -> P=R2 candidate; producing_round=2; R2 records belong to previous parent -> 0 records -> supplementary path
T3 both rejected -> final_parent is_new=False -> F=S, no AR
T4 gate not promoted -> F=P; gate promoted and mini R>P -> F=R; gate promoted mini R<=P -> F=P
T5 R same as P -> F=P; revise failed -> F=P
T6 duplicate receipt -> 1 call only; T7 crash reserved -> re-sent once; T9 quota cap -> RuntimeError; T8 auth error -> FatalFlash
T10 phase_ok(fixtures) requires fixtures.json all_ok (no exit-code trust); T11 eval complete requires len(scores)==2765 per arm
