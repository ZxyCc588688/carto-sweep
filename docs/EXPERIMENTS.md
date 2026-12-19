# Experiments · 实验与复现

[中文](../README.zh-CN.md) · [English](../README.md) · [Results](../records/summary.json) · [Sources](../data/manifest.json)

## Quick checks · 快速核对

Run from the project root in the environment described in the README. Do not enable Python optimization, which disables test assertions.

```sh
python tests/test_sweep.py
python study/test_repair.py
python validation/test_reference.py
python tests/test_model.py
python verify.py
```

The tests cover swept geometry, legal exits, a second barrier, fixed landmarks, strict mode, 1,000 seeded rectangular controls, and an invalid model choice without network access. The verifier reads the supplied logs, checks input hashes, reclassifies each movement with two tolerances, and checks the aggregate metrics. It can run using only the Python standard library.

## Replay · 重新求解

Use a fresh copy. These commands create new folders under `output/`. If either group directory already exists, preserve it and start in another copy. The collector temporarily instruments solver functions in isolated worker processes. Do not call it from a threaded service.

```sh
python study/run.py known --workers 2
python study/run.py fresh --workers 2
python verify.py --compare
```

The last command compares all record fields except timing. Use the reference font and package versions for exact comparisons. A mismatch on another platform warrants checking the font, dependency versions and first differing scene before drawing conclusions. Map inputs contain only selected OSM fields. Their hashes identify the distributed copies. All loaded feature and label objects matched the original snapshots in both profiles at packaging time.

## Interpretation · 统计口径

- The 18 known areas include four previously held out in an earlier study. Each of nine additional cities contributed one area. Montréal and Melbourne requests failed and Sydney was not requested. A cross-city OSM relation and members are shared by Ghent and Bruges. The loaded feature IDs were disjoint. Excluding Ghent, the additional areas went from 47 to 166 resolved rule keys.
- Both profiles use the same street area with distinct symbol settings. Up to 160 buildings and 40 labels are loaded per scene. The 54 scenes represent 27 areas. These convenience samples are not representative of all cities.
- Compare the safe-exit solver against the *same output* plus a repair pass. Buildings that are landmarks, already merged or dropped are skipped by the extra pass. It tries 16 directions and steps of 1, 2, 4, 6, 8, 12 and 16 pixels with a 26-pixel displacement limit. Additional cumulative repair time was about 28% of baseline solver time in the nine-area group. This is not an equal-time test.
- A key contains the affected object, rule and detail. Multiple rules can apply to one feature. Reductions are measured relative to the input for each scene, then averaged. Pair overlap counts each overlapping pair. Union counts affected area once. Neither is a human readability score.
- Of 110 extra moves in the new group, 50 started inside a barrier symbol and 60 only needed more clearance. Of 127 additional resolved keys, 126 concerned roads and one concerned water. The recorded road/water sweep excludes bridges and tunnels. Neighboring buildings are sampled at pixel intervals during repair. No guarantee of continuous clearance between buildings follows.
- The independent checker uses the same map symbols and a separate cross-section algorithm. It cannot detect incorrect source data. Results cover accepted translations only. The optional model adapter is excluded.

原 18 区与新 9 区分开报告。同一街区有两种配置，不能当作两个独立街区。每场最多加载 160 栋建筑和 40 条注记。两组比较的是安全退出求解结果和在该结果上追加修复后的变化。两者计算预算不同。新组额外用时约为原求解耗时的 28%。

违规按对象、规则和详情计数。新组多消解的 127 条次中，126 条涉及道路，1 条涉及水系。额外移动 110 次，其中 60 次只改善间距。桥隧道路不纳入障碍检查，补救阶段对邻楼按像素取样。独立几何复核不等于真实地理核验，也不能代替读图评价。详细记录在 [known](../records/known/) 和 [fresh](../records/fresh/) 中。
