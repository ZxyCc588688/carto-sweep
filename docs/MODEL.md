# Optional selector · 可选模型接口

**Off by default.** No demo, test, or benchmark needs a provider. Tests mock the transport. The adapter has not been tested against a live service in this release review.

The constrained experimental adapter lets a model select a candidate by number. The solver validates the response before applying the edit. The function returns a run summary. It does not interpret general map requests. The separate unconstrained research control lacks these checks and should not be used on production data.

Only for users choosing to send data to DeepSeek: set both `CARTO_ALLOW_NETWORK=1` and `DEEPSEEK_API_KEY` in the process environment via your own secret manager. Never put a key into the repository. Verify provider availability, model name, terms and pricing before use. Requests can expose feature identifiers, conflict types, overlap counts, movement offsets, proposed edits and rejection history. Use only non-sensitive inputs you are authorized to send. Persistent API logging is disabled. Remove both variables after use.

```python
from osm_loader import load_osm_tile
from llm_planner import run_v21_constrained_deepseek

scene = load_osm_tile("data/berlin.json", symbol_profile="standard")
summary = run_v21_constrained_deepseek(scene, tile_id="berlin", max_rounds=1)
print(summary.api_calls, summary.api_errors, summary.new_topo_violations)
```

仅供自愿启用的外部服务实验，可能计费。上面的代码会向 DeepSeek 发送冲突信息、对象编号、候选操作等。请勿使用敏感地图。默认没有网络授权或没有密钥时调用会被拒绝。普通示例和完整复跑都无需配置密钥。本次仅验证了离线模拟，未验证在线服务。
